"""Medical image geometry in an explicitly identified RAS millimetre frame."""

from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import nibabel as nib
import numpy as np
import pyvista as pv
from scipy.ndimage import binary_fill_holes, distance_transform_edt, gaussian_filter, label, map_coordinates
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from skimage.measure import marching_cubes


DEFAULT_ENVELOPE_CLOSING_MM = 7.5
DEFAULT_ENVELOPE_SMOOTH_MM = 1.0


def affine_ok(matrix):
    matrix = np.asarray(matrix, dtype=np.float64)
    if (matrix.shape != (4, 4) or not np.isfinite(matrix).all()
            or not np.allclose(matrix[3], [0, 0, 0, 1])
            or abs(np.linalg.det(matrix[:3, :3])) < 1e-8):
        raise ValueError("坐标变换无效")
    return matrix


def same_grid(image, reference):
    return image.shape == reference.shape and np.allclose(image.affine, reference.affine, atol=2e-4, rtol=0)


def polydata(vertices, triangles):
    return pv.PolyData(vertices, np.column_stack((np.full(len(triangles), 3), triangles)).ravel())


def read_fs_surface(path, reference):
    vertices, triangles, metadata = nib.freesurfer.read_geometry(path, read_metadata=True)
    if metadata:
        axes = np.column_stack((metadata["xras"], metadata["yras"], metadata["zras"]))
        linear = axes * metadata["voxelsize"]
        centre = metadata["cras"]
        expected = nib.affines.from_matvec(linear, centre - linear @ (metadata["volume"] / 2))
        if tuple(metadata["volume"]) != tuple(reference.shape[:3]) or not np.allclose(
            expected, reference.affine, atol=2e-3, rtol=0
        ):
            raise ValueError("FreeSurfer 表面与所选参考体积的几何不符")
    transform = affine_ok(reference.affine) @ np.linalg.inv(reference.header.get_vox2ras_tkr())
    return polydata(nib.affines.apply_affine(transform, vertices), triangles)


@dataclass(frozen=True)
class MaskVolume:
    label: str
    mask: np.ndarray
    affine: np.ndarray

    @classmethod
    def read(cls, path: Path, label, *, positive_intensity=False, reference=None, allow_uniform=False):
        image = nib.load(path)
        if len(image.shape) != 3:
            raise ValueError(f"{label} 必须是三维体积")
        if reference is not None and not same_grid(image, reference):
            raise ValueError(f"{label} 与 T1 参考网格不一致，需提供已配准文件")
        if hasattr(image.header, "get_xyzt_units") and image.header.get_xyzt_units()[0] not in ("mm", "unknown"):
            raise ValueError(f"{label} 的空间单位须为毫米")
        data = np.asarray(image.dataobj)
        if not np.isfinite(data).all():
            raise ValueError(f"{label} 含无效体素")
        if not positive_intensity and np.any((data != 0) & (data != 1)):
            raise ValueError(f"{label} 须为二值掩膜")
        mask = data > 0
        if not allow_uniform and (not mask.any() or mask.all()):
            raise ValueError(f"{label} 没有可用的前景与背景")
        return cls(label, mask, affine_ok(image.affine))

    @property
    def spacing(self):
        basis = self.affine[:3, :3]
        metric = basis.T @ basis
        if not np.allclose(metric, np.diag(np.diag(metric)), atol=1e-5):
            raise ValueError(f"{self.label} 的体素网格存在剪切，需重采样至正交体素")
        return np.sqrt(np.diag(metric))

    def surface(self):
        return surface_from_volume(self.mask, self.affine)

    @cached_property
    def inner_depth_mm(self):
        """Distance inside the mask to the nearest background voxel centre."""
        if not self.mask.any():
            raise ValueError("掩膜没有前景体素。")
        low, high = active_bounds(self.mask)
        bounds = tuple(slice(start, stop) for start, stop in zip(low, high))
        foreground = np.pad(self.mask[bounds], 1)
        result = np.zeros(self.mask.shape, dtype=np.float32)
        result[bounds] = distance_transform_edt(foreground, sampling=self.spacing)[1:-1, 1:-1, 1:-1]
        result.setflags(write=False)
        return result

    @cached_property
    def outer_distance_mm(self):
        """Distance from each outside voxel centre to the nearest mask voxel centre."""
        result = distance_transform_edt(~self.mask, sampling=self.spacing).astype(np.float32)
        result.setflags(write=False)
        return result


def surface_from_volume(volume, affine, *, level=.5):
    active = np.asarray(volume > level)
    if not active.any():
        raise ValueError("体积无法生成表面")
    low, high = active_bounds(active)
    local = volume[tuple(slice(a, b) for a, b in zip(low, high))]
    padded = np.pad(local.astype(np.float32), 1)
    vertices, triangles, _, _ = marching_cubes(padded, level=level, allow_degenerate=False)
    vertices = nib.affines.apply_affine(affine, vertices + low - 1)
    if np.linalg.det(affine[:3, :3]) < 0:
        triangles = triangles[:, ::-1]
    return polydata(vertices, triangles)


def active_bounds(mask):
    axes = [np.flatnonzero(np.any(mask, axis=tuple(other for other in range(3) if other != axis)))
            for axis in range(3)]
    return np.array([line[0] for line in axes]), np.array([line[-1] + 1 for line in axes])


def _largest_component(mask: np.ndarray) -> np.ndarray:
    """Keep the largest foreground component using face connectivity."""
    components, count = label(mask)
    if count <= 1:
        return mask.astype(bool, copy=False)
    sizes = np.bincount(components.ravel())
    return components == (sizes[1:].argmax() + 1)


def envelope_mask(brain: MaskVolume, closing_mm=DEFAULT_ENVELOPE_CLOSING_MM, smooth_mm=DEFAULT_ENVELOPE_SMOOTH_MM):
    """Fill and close the main brain component on a padded local grid."""
    if not np.isfinite([closing_mm, smooth_mm]).all() or closing_mm < 0 or smooth_mm < 0:
        raise ValueError("闭运算与平滑参数须为非负毫米值")
    spacing = brain.spacing
    margin = np.ceil((closing_mm + 4 * smooth_mm) / spacing).astype(int) + 2
    low, high = active_bounds(brain.mask)
    inside = brain.mask[tuple(slice(a, b) for a, b in zip(low, high))]
    inside = np.pad(inside, tuple((int(pad), int(pad)) for pad in margin))
    inside = binary_fill_holes(_largest_component(inside))
    if closing_mm:
        dilated = distance_transform_edt(~inside, sampling=spacing) <= closing_mm
        inside = distance_transform_edt(dilated, sampling=spacing) > closing_mm
        # Closing can seal narrow openings and leave enclosed pockets.
        inside = _largest_component(binary_fill_holes(inside))
    smoothed = gaussian_filter(inside.astype(np.float32), smooth_mm / spacing) if smooth_mm else inside
    affine = brain.affine.copy()
    affine[:3, 3] = nib.affines.apply_affine(brain.affine, low - margin)
    return smoothed, affine


def envelope_surface_from_volume(volume, affine) -> pv.PolyData:
    """Extract the largest surface from an envelope volume and check that it is watertight."""
    mesh = surface_from_volume(volume, affine)
    largest = mesh.connectivity(extraction_mode="largest", label_regions=False)
    if largest.n_cells != mesh.n_cells:
        if not isinstance(largest, pv.PolyData):
            largest = largest.extract_surface(pass_pointid=False, pass_cellid=False)
        mesh = largest.clean(point_merging=False)
        mesh.clear_data()
    if not mesh.n_cells or mesh.n_open_edges or not np.isfinite(mesh.points).all():
        raise ValueError("脑掩膜无法生成有效的闭合包络面。")
    return mesh


def envelope_surface(brain: MaskVolume, closing_mm=DEFAULT_ENVELOPE_CLOSING_MM, smooth_mm=DEFAULT_ENVELOPE_SMOOTH_MM):
    volume, affine = envelope_mask(brain, closing_mm, smooth_mm)
    return envelope_surface_from_volume(volume, affine)


@dataclass(frozen=True)
class DistanceField:
    inverse_affine: np.ndarray
    distances: np.ndarray

    @classmethod
    def from_mask(cls, volume: MaskVolume):
        spacing = volume.spacing
        mask = volume.mask
        inside = distance_transform_edt(mask, sampling=spacing).astype(np.float32)
        outside = distance_transform_edt(~mask, sampling=spacing).astype(np.float32)
        outside -= inside
        return cls(np.linalg.inv(volume.affine), outside)

    def at(self, points):
        voxels = nib.affines.apply_affine(self.inverse_affine, np.atleast_2d(points))
        return map_coordinates(self.distances, voxels.T, order=1, mode="constant", cval=np.nan)


@dataclass(frozen=True)
class MeshDistance:
    mesh: pv.PolyData

    def at(self, points):
        samples = np.atleast_2d(points)
        distances = pv.PolyData(samples).compute_implicit_distance(self.mesh)["implicit_distance"]
        return np.asarray(distances)


@dataclass(frozen=True)
class CorticalDistance:
    mesh: pv.PolyData
    triangles: np.ndarray
    values: np.ndarray
    lengths: np.ndarray
    volume_field: DistanceField

    @classmethod
    def from_surface(cls, mesh, field):
        """Seed a surface graph at crossings of the volumetric lesion boundary."""
        triangles = mesh.faces.reshape(-1, 4)[:, 1:]
        values = field.at(mesh.points)
        n = mesh.n_points
        edges = np.vstack([triangles[:, [i, j]] for i, j in ((0, 1), (1, 2), (2, 0))])
        edges = np.unique(np.sort(edges, axis=1), axis=0)
        edges = edges[np.isfinite(values[edges]).all(axis=1)]
        lengths = np.linalg.norm(mesh.points[edges[:, 0]] - mesh.points[edges[:, 1]], axis=1)
        seed = np.full(n, np.inf)
        crossing = (values[edges[:, 0]] < 0) != (values[edges[:, 1]] < 0)
        crossed = edges[crossing]
        if len(crossed):
            a = np.abs(values[crossed[:, 0]])
            b = np.abs(values[crossed[:, 1]])
            fractions = a / (a + b)
            np.minimum.at(seed, crossed[:, 0], lengths[crossing] * fractions)
            np.minimum.at(seed, crossed[:, 1], lengths[crossing] * (1 - fractions))
        seed[values == 0] = 0
        valid = np.flatnonzero(np.isfinite(seed))
        graph = csr_matrix((
            np.r_[lengths, seed[valid]],
            (np.r_[edges[:, 0], np.full(len(valid), n)], np.r_[edges[:, 1], valid]),
        ), shape=(n + 1, n + 1))
        distances = dijkstra(graph, directed=False, indices=n)[:-1]
        return cls(mesh, triangles, values, distances, field)

    def at(self, points):
        points = np.atleast_2d(points)
        faces = np.atleast_1d(self.mesh.find_closest_cell(points))
        result = np.full(len(points), np.nan)
        signs = self.volume_field.at(points)
        for index, (point, sign, face) in enumerate(zip(points, signs, faces)):
            if not np.isfinite(sign):
                continue
            vertex_ids = self.triangles[face]
            vertices = self.mesh.points[vertex_ids]
            local = self.values[vertex_ids]
            distance = np.min(self.lengths[vertex_ids] + np.linalg.norm(vertices - point, axis=1))
            crossings = []
            for a, b in ((0, 1), (1, 2), (2, 0)):
                if np.isfinite(local[[a, b]]).all() and ((local[a] < 0) != (local[b] < 0)):
                    t = local[a] / (local[a] - local[b])
                    crossings.append(vertices[a] + t * (vertices[b] - vertices[a]))
            if len(crossings) == 2:
                start, end = crossings
                edge = end - start
                denominator = np.dot(edge, edge)
                scale = np.clip(np.dot(point - start, edge) / denominator, 0, 1) if denominator else 0
                distance = min(distance, np.linalg.norm(point - start - scale * edge))
            if np.isfinite(distance):
                result[index] = np.copysign(distance, sign)
        return result
