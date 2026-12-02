"""Interactive editing and persistence of a case's native tumor mask."""

from contextlib import ExitStack
from dataclasses import replace
from datetime import datetime, timezone
import gzip
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from threading import RLock

import nibabel as nib
from nibabel.processing import resample_from_to
import numpy as np
from scipy import ndimage

from .asset_catalog import MNI, NATIVE
from .case import NATIVE_TUMOR_SURFACE, Case, _case_manifest_lock, case_asset_path, load_reference_volume, tumor_mask
from .imaging import MaskVolume, active_bounds, affine_ok
from .placement import write_json
from .slices import _SliceGeometry, _plane_axes


TUMOR_LABEL = "病灶掩膜"


def _read_json(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path.name} 必须是 JSON 对象")
    return data


def _bbox(low, high):
    return tuple(slice(int(start), int(stop)) for start, stop in zip(low, high))


def _finite_array(value, message):
    try:
        array = np.asarray(value, dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(message) from exc
    if not np.isfinite(array).all():
        raise ValueError(message)
    return array


def _scissors_camera(camera):
    if not isinstance(camera, dict):
        raise ValueError("三维剪刀相机参数须为字典")
    vectors = []
    for key in ("position", "focalPoint", "viewUp"):
        message = f"相机 {key} 须为有限的三维向量"
        vector = _finite_array(camera.get(key), message)
        if vector.shape != (3,):
            raise ValueError(message)
        vectors.append(vector)
    position, focal_point, view_up = vectors
    forward = focal_point - position
    forward_length = np.hypot.reduce(forward)
    up_length = np.hypot.reduce(view_up)
    if not np.isfinite(forward_length) or not forward_length:
        raise ValueError("相机位置与焦点须定义有效的观察方向")
    if not np.isfinite(up_length) or not up_length:
        raise ValueError("相机 viewUp 须定义有效的向上方向")
    forward /= forward_length
    right = np.cross(forward, view_up / up_length)
    right_length = np.linalg.norm(right)
    if right_length <= np.finfo(float).eps:
        raise ValueError("相机 viewUp 不可与观察方向共线")
    right /= right_length
    up = np.cross(right, forward)
    up /= np.linalg.norm(up)

    parallel = camera.get("parallelProjection", True)
    if not isinstance(parallel, (bool, np.bool_)):
        raise ValueError("相机 parallelProjection 须为布尔值")
    if parallel:
        message = "相机 parallelScale 须为有限正数"
        scale = _finite_array(camera.get("parallelScale"), message)
        if scale.ndim != 0 or scale <= 0:
            raise ValueError(message)
    else:
        message = "相机 viewAngle 须大于 0 度且小于 180 度"
        angle = _finite_array(camera.get("viewAngle", 30.0), message)
        if angle.ndim != 0 or not 0 < angle < 180:
            raise ValueError(message)
        scale = np.tan(np.deg2rad(angle) / 2)
    return position, np.stack((right, up, forward)), parallel, float(scale)


def _polygon_contains(polygon, u, v):
    u_min, v_min = polygon.min(axis=0)
    u_max, v_max = polygon.max(axis=0)
    bounded = (u_min <= u) & (u <= u_max) & (v_min <= v) & (v <= v_max)
    inside = np.zeros_like(bounded)
    if not bounded.any():
        return inside

    u, v = u[bounded], v[bounded]
    crossings = np.zeros(len(u), dtype=bool)
    boundary = np.zeros_like(crossings)
    for (u0, v0), (u1, v1) in zip(polygon, np.roll(polygon, -1, axis=0)):
        if v0 == v1:
            boundary |= (v == v0) & (min(u0, u1) <= u) & (u <= max(u0, u1))
        else:
            intersection = u0 + (v - v0) * ((u1 - u0) / (v1 - v0))
            # Count shared vertices once for parity, and include points on polygon edges.
            crossings ^= ((v0 > v) != (v1 > v)) & (u < intersection)
            boundary |= (u == intersection) & (min(v0, v1) <= v) & (v <= max(v0, v1))
    inside[bounded] = crossings | boundary
    return inside


def _changed_bounds(changed):
    low, high = [], []
    for axis in range(3):
        lines = np.moveaxis(changed, axis, 0)
        if lines[0].any() and lines[-1].any():
            start, stop = 0, len(lines)
        else:
            occupied = np.flatnonzero(lines.any(axis=(1, 2)))
            start, stop = occupied[0], occupied[-1] + 1
        low.append(start)
        high.append(stop)
    return np.array(low), np.array(high)


def _backup_path(target):
    suffix = next((suffix for suffix in (".nii.gz", ".nii", ".mgz") if target.name.lower().endswith(suffix)), "")
    stem = target.name[:-len(suffix)] if suffix else target.name
    return target.with_name(stem + ".auto.nii.gz")


def _staging_path(stack, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    directory = stack.enter_context(TemporaryDirectory(prefix=".tumor-edit-", dir=target.parent))
    return Path(directory) / target.name


def _fsync(path):
    with path.open("rb+") as stream:
        os.fsync(stream.fileno())


def _copy_backup(stack, source, backup):
    staged = _staging_path(stack, backup)
    if source.name.lower().endswith(".nii.gz"):
        shutil.copyfile(source, staged)
    elif source.suffix.lower() == ".nii":
        with source.open("rb") as original, gzip.open(staged, "wb") as compressed:
            shutil.copyfileobj(original, compressed)
    else:
        # Convert legacy FreeSurfer masks to the backup's NIfTI format.
        image = nib.load(source)
        if isinstance(image, nib.MGHImage):
            image = nib.Nifti1Image.from_image(image)
            image.header.set_xyzt_units("mm")
        nib.save(image, staged)
    _fsync(staged)
    try:
        if os.name == "nt":
            os.rename(staged, backup)
        else:
            os.link(staged, backup)
    except FileExistsError:
        pass


def _save_image(image, path):
    image.header.set_xyzt_units("mm")
    if path.suffix.lower() == ".mgz":
        # Keep legacy manifest paths readable by standard NIfTI/FreeSurfer tools.
        image = nib.MGHImage.from_image(image)
    nib.save(image, path)
    _fsync(path)


def _publish(stack, files):
    """Replace staged outputs and roll back earlier replacements on an I/O failure."""
    previous = {}
    for target, _ in files:
        if target.is_file():
            original = _staging_path(stack, target)
            shutil.copyfile(target, original)
            previous[target] = original
    published = []
    try:
        for target, staged in files:
            if staged is None:
                target.unlink(missing_ok=True)
            else:
                os.replace(staged, target)
            published.append(target)
    except OSError:
        for target in reversed(published):
            if target in previous:
                os.replace(previous[target], target)
            else:
                target.unlink(missing_ok=True)
        raise


def _mask_matches_reference(volume, reference):
    return volume.mask.shape == reference.shape and np.allclose(
        volume.affine, reference.affine, atol=2e-4, rtol=0,
    )


def create_tumor_mask_editor(case: Case) -> "TumorMaskEditor":
    reference = case.reference_image
    if reference is None:
        raise ValueError("编辑病灶掩膜需要参考影像")

    tumor = tumor_mask(case)
    if tumor is not None and not _mask_matches_reference(tumor, reference):
        raise ValueError("病灶掩膜与参考影像不在同一网格")
    mask = np.asarray(tumor.mask, dtype=bool) if tumor is not None else np.zeros(reference.shape, dtype=bool)
    brain = case.brain
    brain_mask = None
    if brain is not None and _mask_matches_reference(brain, reference):
        brain_mask = np.asarray(brain.mask, dtype=bool)

    target = None
    manifest = case.manifest_path
    if manifest is not None and manifest.is_file():
        root = manifest.parent.resolve()
        with _case_manifest_lock:
            data = _read_json(manifest)
        native = case.assets.spaces.get(NATIVE) if case.assets is not None else None
        if "tumor" in data:
            target = case_asset_path(root, data["tumor"])
        elif native is not None and "tumor" in native.overlays:
            target = case_asset_path(root, Path(native.overlays["tumor"]).resolve().relative_to(root))
        else:
            target = case_asset_path(root, "native_space/tumor_mask.nii.gz")
    return TumorMaskEditor(reference, mask, brain_mask, target)


class TumorMaskEditor:
    """Edit a tumor on the native reference grid with bounding-box history."""

    max_history = 30

    def __init__(self, reference, mask, brain_mask, target_path):
        self.reference = reference
        self.brain_mask = brain_mask
        self.target_path = target_path
        self.can_save = target_path is not None
        self.backup_path = _backup_path(target_path) if self.can_save else None
        self._geometry = _SliceGeometry(reference)
        self._canonical = self._orient(mask).copy(order="F")
        native_orientation = nib.orientations.ornt_transform(
            nib.orientations.io_orientation(self._geometry.affine), nib.orientations.io_orientation(reference.affine),
        )
        self._native_orientation = native_orientation
        self._native_mask = None
        self._canonical_brain = self._orient(brain_mask) if brain_mask is not None else None
        self._original = self._canonical.copy(order="K")
        self._saved = self._original
        self._original_difference = self._saved_difference = 0
        self._original_voxels = self._saved_voxels = self._voxels = int(np.count_nonzero(mask))
        self._ml_per_voxel = float(np.prod(self._geometry.spacing)) / 1000
        linear = self._geometry.affine[:3, :3]
        self._metric = linear.T @ linear
        self._brush_extent = np.linalg.norm(self._geometry.inv_affine[:3, :3], axis=1)
        self._metric[np.abs(self._metric) < 1e-12] = 0
        self._undo = []
        self._redo = []
        self._lock = RLock()
        self._had_surface = False

    @property
    def mask(self):
        if self._native_mask is None:
            self._native_mask = nib.orientations.apply_orientation(self._canonical, self._native_orientation)
        return self._native_mask

    def _orient(self, mask):
        return nib.orientations.apply_orientation(mask, self._geometry.orientation)

    def status(self) -> dict:
        with self._lock:
            return {
                "available": True,
                "can_save": self.can_save,
                "has_brain_mask": self.brain_mask is not None,
                "has_auto_backup": bool(self._original_difference or (
                    self.backup_path is not None and self.backup_path.exists()
                )),
                "dirty": bool(self._saved_difference),
                "can_undo": bool(self._undo),
                "can_redo": bool(self._redo),
                "voxels": self._voxels,
                "volume_ml": round(self._voxels * self._ml_per_voxel, 3),
                "target_path": str(self.target_path) if self.can_save else None,
            }

    def _replace_crop(self, bounds, before, after):
        self._voxels += int(np.count_nonzero(after)) - int(np.count_nonzero(before))
        if self._original_voxels:
            original = self._original[bounds]
            self._original_difference += int(np.count_nonzero(after != original)) - int(np.count_nonzero(before != original))
        else:
            self._original_difference = self._voxels
        if self._saved is self._original:
            self._saved_difference = self._original_difference
        elif self._saved_voxels:
            saved = self._saved[bounds]
            self._saved_difference += int(np.count_nonzero(after != saved)) - int(np.count_nonzero(before != saved))
        else:
            self._saved_difference = self._voxels
        self._canonical[bounds] = after
        self._native_mask = None

    def _record(self, bounds, candidate):
        current = self._canonical[bounds]
        changed = np.not_equal(current, candidate, order="F")
        if changed.any():
            low, high = _changed_bounds(changed)
            local = _bbox(low, high)
            offset = np.array([part.start for part in bounds])
            diff = (_bbox(offset + low, offset + high), current[local].copy(order="K"),
                    candidate[local].copy(order="K"))
            self._replace_crop(*diff)
            self._undo.append(diff)
            del self._undo[:-self.max_history]
            self._redo.clear()
        return self.status()

    def _stroke_region(self, points, axis, radius, brush_3d):
        slice_index = points[0, axis]
        extent = radius * self._brush_extent
        if not brush_3d:
            extent[axis] = 0
        shape = np.asarray(self._geometry.shape)
        low = np.maximum(0, np.ceil(points.min(axis=0) - extent - 1e-9).astype(int))
        high = np.minimum(shape, np.floor(points.max(axis=0) + extent + 1e-9).astype(int) + 1)
        plane_axes = [i for i in range(3) if i != axis]
        planar = not brush_3d or not self._metric[axis, plane_axes].any()
        axes = plane_axes if planar else [0, 1, 2]
        points = points[:, axes]
        work_low, work_high, extent = low[axes], high[axes], extent[axes]
        metric = self._metric[np.ix_(axes, axes)]
        distance = np.full(work_high - work_low, np.inf, order="F")
        ends = points[1:] if len(points) > 1 else points
        starts = points[:-1] if len(points) > 1 else points
        for start, end in zip(starts, ends):
            steps = int(np.max(np.abs(end - start)))
            # Bound raster work for long strokes by evaluating shorter pieces of the same capsule.
            segments = np.linspace(start, end, (steps + 23) // 24 + 1) if steps > 24 else (start, end)
            for left, right in zip(segments[:-1], segments[1:]):
                piece_low = np.maximum(work_low, np.ceil(np.minimum(left, right) - extent - 1e-9).astype(int))
                piece_high = np.minimum(work_high, np.floor(np.maximum(left, right) + extent + 1e-9).astype(int) + 1)
                piece = distance[_bbox(piece_low - work_low, piece_high - work_low)]
                self._rasterize(piece, piece_low, left, right, metric)
            if steps:
                centerline = np.rint(np.linspace(start, end, steps + 1)).astype(int) - work_low
                indices = tuple(centerline.T)
                # Cover gaps between voxel centres when the radius is smaller than the grid can resolve.
                distance[indices] = np.minimum(distance[indices], radius**2)
        limit = radius**2 + 1e-9
        if planar:
            normal_shape = [1, 1, 1]
            normal_shape[axis] = high[axis] - low[axis]
            offsets = np.arange(low[axis], high[axis]) - slice_index
            limit = limit - self._metric[axis, axis] * offsets.reshape(normal_shape)**2
            distance = np.expand_dims(distance, axis)
        region = np.less_equal(distance, limit, order="F")
        return _bbox(low, high), region

    @staticmethod
    def _rasterize(region, low, start, end, metric):
        grids = np.ogrid[tuple(slice(n) for n in region.shape)]
        coords = [grid + shift for grid, shift in zip(grids, low - start)]
        distance = sum(weight * grid**2 for weight, grid in zip(metric.diagonal(), coords))
        for i in range(len(coords)):
            for j in range(i + 1, len(coords)):
                if metric[i, j]:
                    distance += 2 * metric[i, j] * coords[i] * coords[j]
        travel = end - start
        direction = metric @ travel
        length_squared = travel @ direction
        if length_squared:
            projection = sum(weight * grid for weight, grid in zip(direction, coords) if weight)
            fraction = np.clip(projection / length_squared, 0, 1)
            distance += fraction * (fraction * length_squared - 2 * projection)
        np.minimum(region, distance, out=region)

    def apply_stroke(self, plane_label: str, anchor_ras, points_uv, *, radius_mm: float = 4.0,
                     mode: str = "paint", brush_3d: bool = False, clip_brain: bool = True) -> dict:
        if mode not in ("paint", "erase"):
            raise ValueError("笔刷模式须为 paint 或 erase")
        try:
            radius = float(radius_mm)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("笔刷半径须在 0.5 到 30 mm 之间") from exc
        if not 0.5 <= radius <= 30:
            raise ValueError("笔刷半径须在 0.5 到 30 mm 之间")
        axis, points = self._geometry._slice_indices(plane_label, anchor_ras, points_uv)
        bounds, region = self._stroke_region(points, axis, radius, brush_3d)
        with self._lock:
            current = self._canonical[bounds]
            if mode == "paint":
                if clip_brain and self._canonical_brain is not None:
                    region &= self._canonical_brain[bounds]
                region |= current
            else:
                np.logical_not(region, out=region)
                region &= current
            return self._record(bounds, region)

    def apply_scissors_3d(self, polygon_uv, camera, viewport_size, *, operation: str = "erase_inside") -> dict:
        """Erase active voxel centers using a polygon in top-left-origin viewport coordinates."""
        if not isinstance(operation, str) or operation not in ("erase_inside", "erase_outside"):
            raise ValueError("三维剪刀模式须为 erase_inside 或 erase_outside")
        message = "三维剪刀多边形须包含至少三个不同的有限二维点"
        polygon = _finite_array(polygon_uv, message)
        if polygon.ndim != 2 or polygon.shape[1] != 2 or len(np.unique(polygon, axis=0)) < 3:
            raise ValueError(message)
        message = "三维视口宽度与高度须为有限正数"
        size = _finite_array(viewport_size, message)
        if size.shape != (2,) or (size <= 0).any():
            raise ValueError(message)
        width, height = map(float, size)
        aspect = width / height
        if not np.isfinite(aspect) or aspect <= 0:
            raise ValueError("三维视口宽高比须为有限正数")
        position, basis, parallel, scale = _scissors_camera(camera)

        # Compute signed area relative to a vertex to avoid cancellation for small polygons.
        u, v = (polygon - polygon[0]).T
        area_twice = np.sum(u[:-1] * v[1:] - v[:-1] * u[1:])
        with self._lock:
            if not self._voxels or area_twice == 0:
                return self.status()
            low, high = active_bounds(self._canonical)
            bounds = _bbox(low, high)
            current = self._canonical[bounds]
            local_ijk = np.argwhere(current)
            affine = self._geometry.affine
            world = (local_ijk + low) @ affine[:3, :3].T + affine[:3, 3]
            x, y, z = ((world - position) @ basis.T).T
            valid = slice(None)
            half_h = scale
            if not parallel:
                valid = z > 1e-3
                x, y = x[valid], y[valid]
                half_h = z[valid] * scale
            half_w = half_h * aspect
            u = 0.5 + 0.5 * (x / half_w)
            v = 0.5 - 0.5 * (y / half_h)
            inside = np.zeros(len(local_ijk), dtype=bool)
            inside[valid] = _polygon_contains(polygon, u, v)
            remove = inside if operation == "erase_inside" else ~inside
            if not remove.any():
                return self.status()

            candidate = current.copy(order="F")
            candidate[tuple(local_ijk[remove].T)] = False
            return self._record(bounds, candidate)

    def fill_holes(self, *, plane_label: str | None = None, anchor_ras=None, fill_3d: bool = True) -> dict:
        with self._lock:
            bounds = _bbox((0, 0, 0), self._canonical.shape)
            if fill_3d:
                return self._record(bounds, ndimage.binary_fill_holes(self._canonical))
            axis, _, _ = _plane_axes(plane_label)
            index, _, _ = self._geometry._slice_position(plane_label, anchor_ras)
            bounds = tuple(slice(index[axis], index[axis] + 1) if i == axis else part
                           for i, part in enumerate(bounds))
            filled = ndimage.binary_fill_holes(self._canonical[bounds].squeeze(axis=axis))
            return self._record(bounds, np.expand_dims(filled, axis=axis))

    def keep_largest_component(self) -> dict:
        with self._lock:
            if not self._voxels:
                return self.status()
            bounds = _bbox(*active_bounds(self._canonical))
            components, count = ndimage.label(self._canonical[bounds], structure=np.ones((3, 3, 3)))
            if count <= 1:
                return self.status()
            largest = np.bincount(components.ravel())[1:].argmax() + 1
            return self._record(bounds, components == largest)

    def undo(self) -> dict:
        with self._lock:
            if self._undo:
                bounds, before, after = diff = self._undo.pop()
                self._replace_crop(bounds, after, before)
                self._redo.append(diff)
            return self.status()

    def redo(self) -> dict:
        with self._lock:
            if self._redo:
                diff = self._redo.pop()
                self._replace_crop(*diff)
                self._undo.append(diff)
            return self.status()

    def build_tumor_mesh(self):
        with self._lock:
            return MaskVolume(TUMOR_LABEL, self.mask, self.reference.affine).surface() if self._voxels else None

    def updated_case(self, case: Case) -> Case:
        with self._lock:
            masks = []
            edited = MaskVolume(TUMOR_LABEL, self.mask.copy(), self.reference.affine) if self._voxels else None
            for item in case.masks:
                if item.label != TUMOR_LABEL:
                    masks.append(item)
                elif edited is not None:
                    masks.append(edited)
                    edited = None
            if edited is not None:
                masks.append(edited)
            return replace(case, masks=tuple(masks))

    def save(self, case: Case) -> tuple[Case, dict]:
        if not self.can_save:
            raise ValueError("当前病例没有可保存的病灶掩膜路径")
        with self._lock, _case_manifest_lock, ExitStack() as stack:
            manifest = case.manifest_path
            root = manifest.parent.resolve()
            data = _read_json(manifest)
            target = self.target_path
            if "tumor" in data and case_asset_path(root, data["tumor"]) != target:
                raise ValueError("病例清单中的病灶掩膜路径已更改，请重新载入病例")

            staged = _staging_path(stack, target)
            image = nib.Nifti1Image(self.mask.astype(np.uint8), self.reference.affine)
            _save_image(image, staged)
            files = [(target, staged)]
            if "tumor" not in data:
                staged = _staging_path(stack, manifest)
                write_json(staged, {**data, "tumor": target.relative_to(root).as_posix()})
                files.append((manifest, staged))

            surface = case_asset_path(root, NATIVE_TUMOR_SURFACE)
            definition = data.get("tumor_surface")
            declared_surface = isinstance(definition, dict) and case_asset_path(root, definition["path"]) == surface
            self._had_surface |= surface.is_file() or declared_surface
            if self._had_surface:
                mesh = self.build_tumor_mesh()
                staged = None
                if mesh is not None:
                    staged = _staging_path(stack, surface)
                    mesh.save(staged)
                    _fsync(staged)
                files.append((surface, staged))

            mni_mask = case_asset_path(root, "mni_1mm/tumor_mask.nii.gz")
            assets = case.assets
            mni = assets.spaces.get(MNI) if assets is not None else None
            if mni_mask.is_file() and mni is not None and assets.native_to_mni is not None:
                reference = load_reference_volume(mni.reference)
                transform = affine_ok(np.loadtxt(assets.native_to_mni))
                world = nib.Nifti1Image(image.dataobj, transform @ self.reference.affine)
                warped = resample_from_to(world, (reference.shape, reference.affine), order=0)
                staged = _staging_path(stack, mni_mask)
                _save_image(warped, staged)
                files.append((mni_mask, staged))

            provenance = case_asset_path(root, "qc/provenance.json")
            if provenance.is_file():
                state = self.status()
                edit = {"edited": True, "backup": self.backup_path.name, "voxels": state["voxels"],
                        "volume_ml": state["volume_ml"], "updated_at": datetime.now(timezone.utc).isoformat()}
                staged = _staging_path(stack, provenance)
                write_json(staged, {**_read_json(provenance), "tumor_mask_manual_edit": edit})
                files.append((provenance, staged))

            if target.is_file() and not self.backup_path.exists():
                _copy_backup(stack, target, self.backup_path)
            _publish(stack, files)
            self._saved = self._canonical.copy(order="K") if self._original_difference else self._original
            self._saved_voxels = self._voxels
            self._saved_difference = 0
            return self.updated_case(case), self.status()

    def restore_auto(self) -> dict:
        with self._lock:
            original = self._original
            if self.backup_path is not None and self.backup_path.is_file():
                backup = MaskVolume.read(self.backup_path, TUMOR_LABEL, reference=self.reference, allow_uniform=True)
                original = self._orient(backup.mask)
            return self._record(_bbox((0, 0, 0), self._canonical.shape), original)
