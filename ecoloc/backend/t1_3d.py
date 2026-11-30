"""Reference T1 geometry and textures in scanner RAS+ millimetres."""

import nibabel as nib
from nibabel.spatialimages import SpatialImage
import numpy as np
import pyvista as pv
from scipy.ndimage import binary_fill_holes, gaussian_filter, label
from skimage.filters import threshold_otsu

from .imaging import surface_from_volume
from .slices import SliceRenderer


class T1Volume3D:
    """Provide a canonical voxel grid for a T1 surface and three slice planes."""

    def __init__(self, reference: SpatialImage):
        if len(reference.shape) != 3 or min(reference.shape) == 0:
            raise ValueError("参考 T1 影像必须是非空的三维体积。")
        image = nib.as_closest_canonical(reference)
        self.shape: tuple[int, int, int] = tuple(image.shape)
        self.affine: np.ndarray = image.affine.copy()
        self.inv_affine: np.ndarray = np.linalg.inv(self.affine)
        self.default_indices: tuple[int, int, int] = tuple(size // 2 for size in self.shape)
        self.intensity: np.ndarray | None = SliceRenderer(image).intensity
        self.valid: bool = self.intensity is not None
        # A uniform positive foreground can map entirely to black in the display window.
        self._unwindowed_image = image if self.valid and not self.intensity.any() else None

    def point_to_indices(self, xyz_mm) -> tuple[int, int, int] | None:
        """Round a scanner RAS+ point to the nearest canonical voxel centre."""
        point = np.asarray(xyz_mm, dtype=float)
        if point.shape != (3,) or not np.isfinite(point).all():
            return None
        with np.errstate(over="ignore", invalid="ignore"):
            indices = np.rint(nib.affines.apply_affine(self.inv_affine, point))
        if not np.isfinite(indices).all() or np.any(indices < 0) or np.any(indices >= self.shape):
            return None
        return tuple(int(value) for value in indices)

    def _clamped_index(self, axis: int, index: int) -> int:
        if not isinstance(axis, (int, np.integer)) or not 0 <= axis < 3:
            raise ValueError("切面轴必须是 0、1 或 2。")
        return min(max(index, 0), self.shape[axis] - 1)

    def index_to_mm(self, axis: int, index: int) -> float:
        """Return the scanner RAS+ coordinate component at the slice centre."""
        centre = np.array(self.default_indices)
        centre[axis] = self._clamped_index(axis, index)
        return float(nib.affines.apply_affine(self.affine, centre)[axis])

    def slice_quad(self, axis: int, index: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return four world corners, their UVs, and a top-down RGB image."""
        index = self._clamped_index(axis, index)
        u_axis, v_axis = (other for other in range(3) if other != axis)
        width, height = self.shape[u_axis], self.shape[v_axis]
        tcoords = np.array(((0, 0), (1, 0), (1, 1), (0, 1)), dtype=np.float32)
        voxels = np.empty((4, 3), dtype=float)
        voxels[:, axis] = index
        voxels[:, u_axis] = tcoords[:, 0] * width - .5
        voxels[:, v_axis] = tcoords[:, 1] * height - .5
        corners = nib.affines.apply_affine(self.affine, voxels).astype(np.float32)

        if self.intensity is None:
            rgb = np.zeros((height, width, 3), dtype=np.uint8)
        else:
            # PyVista flips rows on upload, so the top row goes to VTK v = height - 1.
            layer = np.take(self.intensity, index, axis=axis).T[::-1]
            rgb = np.repeat(layer[..., None], 3, axis=-1)
        return corners, tcoords, rgb

    def build_3d_surface(self, target_faces: int = 68000) -> pv.PolyData:
        """Extract a mesh around the largest foreground region on a sampled grid."""
        if self.intensity is None:
            raise ValueError("参考 T1 影像没有有效的正体素，无法生成三维表面。")
        if target_faces <= 0:
            raise ValueError("三维表面的目标面数必须大于零。")

        steps = tuple((size + 127) // 128 for size in self.shape)
        sampling = tuple(slice(None, None, step) for step in steps)
        if self._unwindowed_image is not None:
            raw = np.asarray(self._unwindowed_image.dataobj[sampling])
            sampled = np.isfinite(raw) & (raw > 0)
        else:
            sampled = self.intensity[sampling]
        if not sampled.any():
            raise ValueError("参考 T1 影像没有可提取的三维前景。")

        sigma = tuple(1.5 if step > 1 else .75 for step in steps)
        smoothed = gaussian_filter(sampled, sigma=sigma, output=np.float32)
        components, count = label(smoothed > threshold_otsu(smoothed))
        if not count:
            raise ValueError("参考 T1 影像没有可提取的三维前景。")
        largest = np.bincount(components.ravel())[1:].argmax() + 1
        foreground = binary_fill_holes(components == largest)
        affine = self.affine.copy()
        affine[:3, :3] *= steps
        try:
            mesh = surface_from_volume(foreground, affine)
        except (RuntimeError, ValueError) as exc:
            raise ValueError("无法从参考 T1 影像提取有效的三维表面。") from exc
        if mesh.n_cells > target_faces:
            mesh = mesh.decimate(1 - target_faces / mesh.n_cells)
        if not mesh.n_cells:
            raise ValueError("无法从参考 T1 影像提取有效的三维表面。")
        return mesh
