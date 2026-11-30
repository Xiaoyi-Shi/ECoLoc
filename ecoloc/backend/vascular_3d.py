"""Vascular volumes and isosurfaces in scanner RAS+ millimetres."""

from dataclasses import dataclass
import math
from pathlib import Path

import nibabel as nib
from nibabel.spatialimages import SpatialImage
import numpy as np
import pyvista as pv
from vtkmodules.vtkFiltersCore import vtkBinnedDecimation

from .imaging import active_bounds, affine_ok, polydata, same_grid


@dataclass(frozen=True)
class VascularContinuousVolume:
    """Padded uint8 vesselness grid with its voxel-to-scanner transform."""

    grid: pv.ImageData
    affine: np.ndarray
    lower: float
    upper: float
    voxels: int
    shape: tuple[int, int, int]


def _continuous_render_grid(values, affine, lower, upper) -> VascularContinuousVolume:
    # Use the exact display cutoff even when it falls between adjacent float32 values.
    active = values > np.float64(lower)
    voxels = int(np.count_nonzero(active))
    if not voxels:
        raise ValueError("当前阈值下没有可显示的血管体素，请调低阈值。")
    low, high = active_bounds(active)
    bounds = tuple(slice(start, stop) for start, stop in zip(low, high))
    scaled = values[bounds].astype(np.float64)
    np.clip(scaled, lower, upper, out=scaled)
    scaled -= lower
    scaled /= upper - lower
    scaled *= 255
    np.rint(scaled, out=scaled)
    u8 = scaled.astype(np.uint8)
    np.maximum(u8, active[bounds], out=u8)
    # A one-voxel frame at the lower window bound maps to zero on all faces.
    u8 = np.pad(u8, 1)

    shift = np.eye(4, dtype=np.float64)
    shift[:3, 3] = low - 1
    grid = pv.ImageData(dimensions=u8.shape, origin=(0., 0., 0.), spacing=(1., 1., 1.))
    grid.point_data["vesselness"] = u8.ravel(order="F")
    return VascularContinuousVolume(grid, affine @ shift, float(lower), float(upper), voxels, u8.shape)


def _canonical_volume(image, label):
    if len(image.shape) != 3 or min(image.shape) == 0:
        raise ValueError(f"{label} 必须是非空的三维体积。")
    if hasattr(image.header, "get_xyzt_units") and image.header.get_xyzt_units()[0] not in ("mm", "unknown"):
        raise ValueError(f"{label} 的空间单位须为毫米。")
    affine_ok(image.affine)
    return nib.as_closest_canonical(image)


def _bounds(image):
    # Project the full voxel extent, including the half-voxel margin at the edges.
    linear = image.affine[:3, :3]
    half_size = np.asarray(image.shape) / 2
    centre = nib.affines.apply_affine(image.affine, half_size - .5)
    radius = np.abs(linear) @ half_size
    return centre - radius, centre + radius


def _check_alignment(image, reference, label):
    if image.shape == reference.shape:
        aligned = same_grid(image, reference)
    else:
        low, high = _bounds(image)
        ref_low, ref_high = _bounds(reference)
        aligned = np.all(np.minimum(high, ref_high) - np.maximum(low, ref_low) > 2e-4)
    if not aligned:
        raise ValueError(f"{label} 与 T1 参考空间不一致，需提供已配准文件")


def _reduce_surface(mesh, target_faces, grid_size):
    # Pre-reduce dense contours before the more expensive edge-collapse pass.
    # Using input points keeps the surviving vertices on the original isosurface.
    bin_limit = target_faces * 1.5
    if mesh.n_cells > 2 * target_faces:
        spans = np.asarray(mesh.bounds)[1::2] - np.asarray(mesh.bounds)[::2]
        proportions = spans / spans.max()
        longest = max(2, round(grid_size * math.sqrt(bin_limit / mesh.n_cells) * 1.5))
        decimator = vtkBinnedDecimation()
        decimator.SetInputData(mesh)
        decimator.AutoAdjustNumberOfDivisionsOff()
        decimator.SetPointGenerationModeToUseInputPoints()
        while longest >= 2:
            divisions = np.maximum(1, np.rint(proportions * longest).astype(int))
            decimator.SetNumberOfDivisions(*divisions)
            decimator.Update()
            candidate = pv.wrap(decimator.GetOutput())
            faces = candidate.n_cells
            if 0 < faces <= bin_limit:
                mesh = candidate
                break
            if not faces:
                break
            longest = min(longest - 1, int(longest * math.sqrt(bin_limit / faces)))

    if target_faces < mesh.n_cells <= 2 * target_faces:
        candidate = mesh.decimate_pro(1 - target_faces / mesh.n_cells, preserve_topology=False)
        if candidate.n_cells:
            mesh = candidate
    if mesh.n_cells <= target_faces:
        return mesh

    # Very small budgets can be below the minimum for edge collapse.
    indices = np.linspace(0, mesh.n_cells - 1, target_faces, dtype=int)
    triangles = mesh.faces.reshape(-1, 4)[indices, 1:]
    points, triangles = np.unique(triangles, return_inverse=True)
    return polydata(mesh.points[points], triangles.reshape(-1, 3))


class VascularVolume3D:
    """A registered scalar volume with display defaults derived from its foreground."""

    def __init__(
        self, image: SpatialImage, label: str = "血管模态", *, default_threshold: float | None = None,
    ):
        image = _canonical_volume(image, label)
        self.shape = image.shape
        self.affine = affine_ok(image.affine).copy()
        values = np.asarray(image.dataobj)
        if np.iscomplexobj(values):
            raise ValueError(f"{label} 的体素须为实数。")
        with np.errstate(over="ignore"):
            self.data = np.ascontiguousarray(values, dtype=np.float32)
        self.label = label
        if not np.isfinite(self.data).all():
            raise ValueError(f"{label} 含无效体素。")
        self.min_value = float(self.data.min())
        self.max_value = float(self.data.max())
        if self.max_value <= 0 or self.max_value <= self.min_value:
            raise ValueError(f"{label} 没有可分离的正值前景或强度为常数。")

        self.is_binary = self.min_value == 0 and self.max_value == 1 and not np.any(
            (self.data != 0) & (self.data != 1)
        )
        if self.is_binary:
            self.slider_min, self.slider_max, self.default_threshold, self.step = .05, .95, .5, .05
        else:
            self.slider_min, self.slider_max, self.default_threshold, self.step = self._continuous_thresholds()
        if default_threshold is not None:
            if (type(default_threshold) not in (int, float)
                    or not self.slider_min <= default_threshold <= self.slider_max):
                raise ValueError(f"{label} 的默认阈值须在可调范围内。")
            self.default_threshold = float(default_threshold)
        self._edge_max = max(
            float(np.take(self.data, edge, axis=axis).max())
            for axis in range(3) for edge in (0, -1)
        )

    @classmethod
    def read(
        cls, path: Path | str, label: str = "血管模态", *, reference: SpatialImage | None = None,
    ) -> "VascularVolume3D":
        image = _canonical_volume(nib.load(path), label)
        if reference is not None:
            _check_alignment(image, _canonical_volume(reference, "参考 T1"), label)
        return cls(image, label)

    def _continuous_thresholds(self):
        base = max(0., self.min_value)
        span = self.max_value - base
        precision = 2 - round(math.log10(span))
        step = 10. ** -precision
        first = round((base + span * .03) / step) * step
        if first <= base:
            first += step
        previous = float(np.nextafter(np.float32(self.max_value), np.float32(0.)))
        # Leave room for NumPy's float32 comparison even when the data range is very narrow.
        upper = min(base + span * .95, (self.max_value + previous) / 2 - step)
        last = round(upper / step) * step
        positive = self.data[self.data > 0]
        default = np.percentile(positive, 99.5)
        default = round(float(default) / step) * step
        return tuple(round(value, precision) for value in (first, last, np.clip(default, first, last), step))

    def threshold_info(self) -> dict:
        return {
            "label": self.label, "min": float(self.slider_min), "max": float(self.slider_max),
            "data_min": float(self.min_value), "data_max": float(self.max_value),
            "default": float(self.default_threshold), "step": float(self.step), "is_binary": bool(self.is_binary),
        }

    def voxel_count(self, threshold: float) -> int:
        return int(np.count_nonzero(self.data > threshold))

    def build_surface(self, threshold: float, target_faces: int = 80000) -> pv.PolyData:
        try:
            threshold = float(threshold)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("血管阈值必须是有限数值。") from exc
        if not math.isfinite(threshold):
            raise ValueError("血管阈值必须是有限数值。")
        if not isinstance(target_faces, (int, np.integer)) or target_faces <= 0:
            raise ValueError("血管表面的目标面数必须是正整数。")

        count = self.voxel_count(threshold)
        if count == 0:
            raise ValueError("当前阈值下没有可显示的血管体素，请调低阈值。")
        if threshold <= self.min_value or count == self.data.size:
            raise ValueError("阈值过低，请调高阈值以分离血管结构。")

        # Exclude exact matches in VTK, including values that round up in the voxel count.
        level = math.nextafter(max(threshold, float(np.float32(threshold))), math.inf)
        pad = int(self._edge_max >= level)
        data = np.pad(self.data, 1, constant_values=self.min_value) if pad else self.data
        # VTK's first axis is contiguous, so reverse the axes of the C-order buffer.
        grid = pv.ImageData(dimensions=data.shape[::-1])
        grid.point_data["intensity"] = data.ravel()
        mesh = grid.contour([level], method="flying_edges", compute_scalars=False)
        if not mesh.n_cells:
            raise ValueError("无法提取当前阈值的三维血管表面。")
        mesh.points = nib.affines.apply_affine(self.affine, mesh.points[:, ::-1] - pad)
        if np.linalg.det(self.affine[:3, :3]) > 0:
            mesh.flip_faces(inplace=True)
        if mesh.n_cells > target_faces:
            mesh = _reduce_surface(mesh, target_faces, max(self.shape))
        return mesh
