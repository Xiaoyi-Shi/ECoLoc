"""Domain operations used by the localization workbench."""

from collections.abc import Sequence
from dataclasses import replace
from itertools import combinations
import math
from numbers import Integral
from pathlib import Path

import cv2
from nibabel import Nifti1Image, as_closest_canonical
from nibabel.filebasedimages import ImageFileError
from nibabel.processing import resample_from_to
import numpy as np
import pyvista as pv
from scipy.spatial.transform import Rotation

from .asset_catalog import NATIVE, OVERLAYS, _positive_outward_margin_mm, get_saved_vascular_surface
from .case import (
    decode_coordinate_frame, file_hash, has_registered_brain_mask, load_reference_volume, read_contacts,
    saved_hd_bet_mask, tumor_mask,
)
from .exchange import read_localization
from .imaging import (
    DEFAULT_ENVELOPE_CLOSING_MM, DEFAULT_ENVELOPE_SMOOTH_MM, MaskVolume, envelope_mask,
    envelope_surface_from_volume, surface_from_volume,
)
from .electrode_mesh import ElectrodeArrayVisuals, make_array_visuals
from .parcellation import (
    SurfaceParcellation, build_parcellated_display_mesh, lookup_contact_regions, parcellation_legend,
    read_surface_annot, recolor_parcellated_mesh,
)
from .placement import Contact, ElectrodeArray, Placement, array_contact_diameter, finite_number, normalize_angle
from .project import BRAIN_TUMOR_ENVELOPE, Project
from .registration import landmark_arrays, look_at_camera, read_landmarks, solve_calibrated, unit
from .signals import mapped_interval
from .slices import SliceRenderer
from .t1_3d import T1Volume3D
from .template import ArrayTemplate
from .tumor_editor import TumorMaskEditor, create_tumor_mask_editor
from .vascular_3d import VascularContinuousVolume, VascularVolume3D, _continuous_render_grid, _reduce_surface


DEFAULT_ENVELOPE = (DEFAULT_ENVELOPE_CLOSING_MM, DEFAULT_ENVELOPE_SMOOTH_MM)
MAX_VASCULAR_OUTWARD_MM = 5.
SAVED_VASCULAR_OUTWARD_MM = 5.

ELECTRODE_PRESETS = tuple(
    {"id": key, "label": label, "kind": kind, "rows": rows, "cols": cols,
     "pitch_mm": pitch, "contact_diameter_mm": diameter}
    for key, label, kind, rows, cols, pitch, diameter in (
        ("grid-4x8-10", "4×8 标准网格 (10 mm · Ø2.3 mm)", "grid", 4, 8, 10., 2.3),
        ("grid-4x4-10", "4×4 标准网格 (10 mm · Ø2.3 mm)", "grid", 4, 4, 10., 2.3),
        ("grid-2x8-5", "2×8 高密网格 (5 mm · Ø2.0 mm)", "grid", 2, 8, 5., 2.),
        ("grid-4x8-4", "4×8 高密网格 (4 mm · Ø1.5 mm)", "grid", 4, 8, 4., 1.5),
        ("strip-1x8-10", "1×8 皮层条带 (10 mm · Ø2.3 mm)", "strip", 1, 8, 10., 2.3),
        ("strip-1x6-10", "1×6 皮层条带 (10 mm · Ø2.3 mm)", "strip", 1, 6, 10., 2.3),
        ("strip-1x4-10", "1×4 皮层条带 (10 mm · Ø2.3 mm)", "strip", 1, 4, 10., 2.3),
    )
)


def validate_envelope_parameters(closing, smoothing) -> tuple[float, float]:
    try:
        closing, smoothing = float(closing), float(smoothing)
    except (TypeError, OverflowError) as exc:
        raise ValueError(str(exc)) from exc
    if not (0 <= closing <= 12 and 0 <= smoothing <= 5):
        raise ValueError("闭运算上限 12 mm，平滑上限 5 mm")
    return closing, smoothing


def derive_envelope_surface(case, parameters):
    reference = case.reference_image
    closing, smoothing, *source = parameters
    brain = case.brain if not source and case.brain is not None else _registered_brain_mask(case)
    if source:
        if source != [BRAIN_TUMOR_ENVELOPE]:
            raise ValueError("包络面来源无效。")
        tumor = tumor_mask(case)
        if tumor is None:
            raise ValueError("联合贴合面需要肿瘤掩膜。")
        if tumor.mask.shape != brain.mask.shape or not np.allclose(tumor.affine, brain.affine, atol=2e-4, rtol=0):
            raise ValueError("肿瘤掩膜与脑掩膜不在同一网格。")
        brain = replace(brain, mask=brain.mask | tumor.mask)
    volume, affine = envelope_mask(brain, closing, smoothing)
    mesh = envelope_surface_from_volume(volume, affine)
    image = Nifti1Image((volume >= .5).astype(np.uint8), affine)
    aligned = resample_from_to(image, (reference.shape, reference.affine), order=0)
    return mesh, np.asarray(aligned.dataobj) > 0


def compute_overlay_camera(photo_size, base_camera, yaw, pitch, roll, zoom, pan_x, pan_y):
    try:
        values = np.array([yaw, pitch, roll, zoom, pan_x, pan_y], dtype=float)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError("虚拟相机参数无效。") from exc
    if values.shape != (6,) or not np.isfinite(values).all() or not .35 <= values[3] <= 3:
        raise ValueError("虚拟相机参数无效。")
    yaw, pitch, roll, zoom, pan_x, pan_y = values
    eye, centre, up, scale = base_camera
    orbit = np.asarray(eye) - centre
    orbit = Rotation.from_rotvec(unit(up) * np.deg2rad(yaw)).apply(orbit)
    right = unit(np.cross(-orbit, up))
    tilt = Rotation.from_rotvec(right * np.deg2rad(pitch))
    orbit, up = tilt.apply(orbit), tilt.apply(up)
    up = Rotation.from_rotvec(unit(-orbit) * np.deg2rad(roll)).apply(up)
    right = unit(np.cross(-orbit, up))
    centre = centre + pan_x * right + pan_y * up
    eye = centre + orbit
    fov = float(np.rad2deg(2 * np.arctan(scale / (np.linalg.norm(orbit) * zoom))))
    pose = look_at_camera(photo_size, eye, centre, up, fov)
    return pose, eye, centre, up, fov


def solve_photo_registration(photo_size, calibration, saved_landmarks, pick_layers, initial_pose=None):
    source = calibration
    landmarks = ()
    if saved_landmarks is not None:
        landmarks = read_landmarks(saved_landmarks, photo_size, pick_layers)
        source = (*calibration[:2], *landmark_arrays(landmarks))
    try:
        pose, diagnostics = solve_calibrated(photo_size, *source, initial=initial_pose)
    except cv2.error as exc:
        raise ValueError(str(exc)) from exc
    for row, landmark in zip(diagnostics, landmarks):
        row["surface_id"] = landmark.surface_id
    fit = [row["error_px"] for row in diagnostics if row["use"] == "fit"]
    holdout = [row["error_px"] for row in diagnostics if row["use"] == "holdout"]
    summary = f"拟合点 {len(fit)} · 中位数 {np.median(fit):.2f} px"
    summary += f" · 留出点中位数 {np.median(holdout):.2f} px" if holdout else " · 无留出点"
    return pose, diagnostics, summary


def load_surface_annot_file(
    mesh: pv.PolyData, path: Path | str, *, hemisphere: str = "", atlas_id: str | None = None,
    label: str | None = None,
) -> SurfaceParcellation:
    return read_surface_annot(path, expected_vertices=mesh.n_points, hemisphere=hemisphere,
                              atlas_id=atlas_id, label=label)


def prepare_parcellated_surface(
    full_mesh: pv.PolyData, parcellation: SurfaceParcellation, *, max_faces: int = 68000,
    palette: str = "muted", highlight_region: str | None = None,
) -> tuple[pv.PolyData, np.ndarray]:
    return build_parcellated_display_mesh(full_mesh, parcellation, max_faces=max_faces, palette=palette,
                                         highlight_region=highlight_region)


def recolor_parcellated_surface(
    display_mesh: pv.PolyData, cell_vertex_indices: np.ndarray, parcellation: SurfaceParcellation, *,
    palette: str = "muted", highlight_region: str | None = None,
) -> np.ndarray:
    return recolor_parcellated_mesh(display_mesh, cell_vertex_indices, parcellation, palette=palette,
                                   highlight_region=highlight_region)


def get_parcellation_legend(parcellations: Sequence[SurfaceParcellation], *, palette: str = "muted") -> list[dict]:
    return parcellation_legend(parcellations, palette=palette)


def compute_contact_regions(
    placement: Placement, cortical_surfaces: Sequence[tuple[str, pv.PolyData, SurfaceParcellation]], *,
    max_distance_mm: float = 15.0,
) -> dict[str, dict]:
    return lookup_contact_regions(placement.contacts, cortical_surfaces, max_distance_mm=max_distance_mm)


def build_slice_renderer(case) -> SliceRenderer:
    colors = {"病灶掩膜": (235, 175, 110), "血管掩膜": (115, 218, 224)}
    static_masks = [(item.label, item.mask, colors.get(item.label, (235, 175, 110))) for item in case.masks]
    if case.brain is not None:
        static_masks.append(("脑掩膜", case.brain.mask, (139, 176, 220)))
    return SliceRenderer(case.reference_image, static_masks)


def build_t1_volume_3d(case) -> T1Volume3D | None:
    reference = case.reference_image
    return None if reference is None else T1Volume3D(reference)


def build_t1_3d_surface(case) -> pv.PolyData:
    volume = build_t1_volume_3d(case)
    if volume is None:
        raise ValueError("当前病例缺少三维参考 T1 影像。")
    return volume.build_3d_surface()


def has_t1_brain_surface(case) -> bool:
    return has_registered_brain_mask(case)


def has_tumor_placement_surface(case) -> bool:
    return has_registered_brain_mask(case) and tumor_mask(case) is not None


def _registered_brain_mask(case):
    reference, brain = case.reference_image, case.brain
    if reference is None:
        raise ValueError("需要参考影像与已配准的脑掩膜。")
    if brain is None:
        # Older T1 uploads saved the mask beside the envelope without a manifest entry.
        path = saved_hd_bet_mask(case)
        if path is None:
            raise ValueError("需要参考影像与已配准的脑掩膜。")
        try:
            brain = MaskVolume.read(path, "HD-BET 脑掩膜", reference=reference)
        except (ImageFileError, EOFError) as exc:
            raise ValueError("无法读取已保存的 HD-BET 脑掩膜。") from exc
    if brain.mask.shape != reference.shape or not np.allclose(brain.affine, reference.affine, atol=2e-4, rtol=0):
        raise ValueError("脑掩膜与参考影像不在同一网格。")
    return brain


def build_t1_brain_surface(case) -> pv.PolyData:
    """Build a display surface in native scanner RAS from an existing brain mask."""
    mesh = _registered_brain_mask(case).surface()
    if mesh.n_cells > 68000:
        mesh = mesh.decimate(1 - 68000 / mesh.n_cells)
    return mesh


def get_vascular_volume_info(case) -> dict | None:
    volume = case.vascular_volume
    if volume is None:
        return None
    info = volume.threshold_info()
    info["continuous_available"] = not volume.is_binary
    if not volume.is_binary:
        info.update(_continuous_vascular_window(case, volume))
    return info


def _on_vascular_grid(data, affine, volume, *, background=0.):
    if data.shape == volume.shape and np.allclose(affine, volume.affine, atol=2e-4, rtol=0):
        return data
    if data.dtype == np.bool_:
        data = data.astype(np.uint8)
    image = Nifti1Image(data, affine)
    aligned = resample_from_to(image, (volume.shape, volume.affine), order=0, cval=background)
    return np.asarray(aligned.dataobj)


def _continuous_vascular_window(case, volume):
    minimum, maximum = volume.min_value, volume.max_value
    base = max(0., minimum)
    saved_mask = next((mask for mask in case.masks if mask.label == OVERLAYS["vascular"][1]), None)
    foreground = np.empty(0, dtype=np.float32)
    if saved_mask is not None:
        aligned = _on_vascular_grid(saved_mask.mask, saved_mask.affine, volume)
        foreground = volume.data[aligned > 0]
        foreground = foreground[foreground > minimum]

    if foreground.size:
        cutoff, upper = (float(value) for value in np.percentile(foreground, [5, 95]))
        lower = max(minimum, .72 * cutoff)
        if upper <= lower:
            upper = float(np.percentile(foreground, 99.5))
    else:
        foreground = volume.data[volume.data > base]
        lower, upper = (float(value) for value in np.percentile(foreground, [90, 99.5]))

    first, last = math.nextafter(minimum, maximum), math.nextafter(maximum, minimum)
    lower = min(max(first, lower), last)
    if upper <= lower:
        upper = maximum
    if lower < base:
        base = minimum
    step_scale = (upper - base) / 1000
    if lower > max(base, first):
        step_scale = min(step_scale, (lower - base) / 20)
    step = 10. ** math.floor(math.log10(step_scale))
    return {
        "continuous_default_lower": lower,
        "continuous_default_upper": upper,
        "continuous_min": max(first, min(lower, base + step)),
        "continuous_max": min(last, upper),
        "continuous_step": step,
    }


def _vascular_search_assets(case):
    native = case.assets.spaces[NATIVE] if case.assets and case.active_vascular_method else None
    method = native.vascular.get(case.active_vascular_method) if native else None
    if method is None:
        return None, None, 0.
    search_roi = method.search_roi or native.overlays.get("vascular_search")
    if method.outward_response is not None:
        margin = _positive_outward_margin_mm(getattr(method, "outward_margin_mm", None))
        outward_max = min(MAX_VASCULAR_OUTWARD_MM, margin) if margin is not None else SAVED_VASCULAR_OUTWARD_MM
        return search_roi, method.outward_response, outward_max
    if method.unclipped_probability is not None:
        return search_roi, method.unclipped_probability, MAX_VASCULAR_OUTWARD_MM
    return search_roi, None, 0.


def _vascular_search_domain(case, path):
    brain = _registered_brain_mask(case)
    if path is None:
        return brain, brain.mask, False
    try:
        saved_roi = MaskVolume.read(path, "已保存的血管搜索区", reference=case.reference_image)
    except (ImageFileError, EOFError) as exc:
        raise ValueError("无法读取已保存的血管搜索区。") from exc
    domain = brain.mask & saved_roi.mask
    if not domain.any():
        raise ValueError("已保存的血管搜索区与脑掩膜没有交集。")
    return brain, domain, bool(np.any(brain.mask & ~domain))


def get_vascular_search_info(case) -> dict | None:
    """Expose the depth range supported by the currently selected saved assets."""
    if case.vascular_volume is None and not any(mask.label == OVERLAYS["vascular"][1] for mask in case.masks):
        return None
    search_roi, outward_response, outward_max = _vascular_search_assets(case)
    try:
        brain, domain, limited = _vascular_search_domain(case, search_roi)
        depths = brain.inner_depth_mm[domain]
    except (ValueError, OSError):
        return None
    step = 0.5
    minimum, maximum = (max(step, math.ceil((float(value) - 1e-4) / step) * step)
                        for value in (depths.min(), depths.max()))
    info = {"min": minimum, "max": maximum, "step": step, "default": maximum, "limited": limited}
    if outward_response is not None and case.vascular_volume is not None:
        info["outward_max"] = outward_max
    return info


def _load_outward_vascular_response(brain, path):
    try:
        response = load_reference_volume(path)
        values = np.asarray(response.dataobj)
    except (ImageFileError, EOFError) as exc:
        raise ValueError("无法读取脑外血管响应图。") from exc
    if response.shape != brain.mask.shape or not np.allclose(
        response.affine, brain.affine, rtol=0, atol=2e-4,
    ):
        raise ValueError("脑外血管响应图与脑掩膜不在同一网格。")
    if np.iscomplexobj(values) or not np.isfinite(values).all():
        raise ValueError("脑外血管响应图须为有限实数。")
    return values


def _outward_vascular_mask(volume, brain, path, outward_mm, threshold):
    values = _load_outward_vascular_response(brain, path)
    level = volume.default_threshold if threshold is None else threshold
    if not math.isfinite(level) or level <= 0:
        raise ValueError("用于脑外预览的血管阈值须大于 0。")
    return ~brain.mask & (brain.outer_distance_mm <= outward_mm + 1e-4) & (values > level)


def build_vascular_continuous_volume(
    case, threshold=None, *, depth_mm=None, outward_mm=0.0, upper=None,
) -> VascularContinuousVolume:
    """Build a continuous vesselness grid for display in native scanner RAS+."""
    volume = case.vascular_volume
    if volume is None:
        raise ValueError("当前病例缺少三维血管模态影像。")
    if volume.is_binary:
        raise ValueError("二值血管体积不支持连续体积渲染。")
    try:
        depth_mm = None if depth_mm is None else float(depth_mm)
        outward_mm = float(outward_mm)
        lower = None if threshold is None else float(threshold)
        upper = None if upper is None else float(upper)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("搜索深度、外扩距离和强度窗须为有限数值。") from exc
    if depth_mm is not None and (not math.isfinite(depth_mm) or depth_mm <= 0):
        raise ValueError("搜索深度须为有限正数（mm）。")
    if not 0 <= outward_mm <= MAX_VASCULAR_OUTWARD_MM:
        raise ValueError(f"脑外扩展须在 0–{MAX_VASCULAR_OUTWARD_MM:g} mm 内。")
    if lower is not None and not volume.min_value < lower < volume.max_value:
        raise ValueError("血管阈值须为有限数值，且介于体积最小和最大强度之间。")

    if lower is None or upper is None:
        defaults = _continuous_vascular_window(case, volume)
        if lower is None:
            lower = defaults["continuous_default_lower"]
    if upper is not None and (not math.isfinite(upper) or upper <= lower):
        raise ValueError("强度窗上限须为有限数值且高于血管阈值。")

    values = volume.data
    if depth_mm is not None or outward_mm:
        search_roi, outward_response, outward_max = _vascular_search_assets(case)
        if outward_mm and outward_response is None:
            raise ValueError("当前算法缺少脑外血管响应，需要重新提取。")
        if outward_mm > outward_max:
            raise ValueError(f"脑外扩展不能超过已保存的 {outward_max:g} mm。")
        if depth_mm is not None:
            brain, domain, _ = _vascular_search_domain(case, search_roi)
            region = domain & (brain.inner_depth_mm <= depth_mm + 1e-4)
            region = _on_vascular_grid(region, brain.affine, volume)
            values = np.where(region, values, volume.min_value)
        else:
            brain = _registered_brain_mask(case)
        if outward_mm:
            response = _load_outward_vascular_response(brain, outward_response)
            outside = ~brain.mask & (brain.outer_distance_mm <= outward_mm + 1e-4)
            with np.errstate(over="ignore"):
                outward = np.where(outside, response, volume.min_value).astype(np.float32, copy=False)
            if not np.isfinite(outward).all():
                raise ValueError("脑外血管响应图超过可显示的强度范围。")
            outward = _on_vascular_grid(outward, brain.affine, volume, background=volume.min_value)
            values = np.maximum(values, outward)

    if upper is None:
        upper = defaults["continuous_default_upper"]
        if upper <= lower:
            upper = max(float(values.max()), lower + 1e-5, math.nextafter(lower, math.inf))
    return _continuous_render_grid(values, volume.affine, lower, upper)


def build_vascular_search_surface(case, depth_mm, threshold=None, target_faces: int = 80000, *, outward_mm=0):
    """Preview a vascular mask within the selected brain depth and outside margin."""
    try:
        depth_mm = float(depth_mm)
        outward_mm = float(outward_mm)
        threshold = None if threshold is None else float(threshold)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("搜索深度、外扩距离和阈值须为有限数值。") from exc
    if not math.isfinite(depth_mm) or depth_mm <= 0:
        raise ValueError("搜索深度须为正数（mm）。")
    if not 0 <= outward_mm <= MAX_VASCULAR_OUTWARD_MM:
        raise ValueError(f"脑外扩展须在 0–{MAX_VASCULAR_OUTWARD_MM:g} mm 内。")
    if not isinstance(target_faces, (int, np.integer)) or target_faces <= 0:
        raise ValueError("血管表面的目标面数必须是正整数。")
    search_roi, outward_response, outward_max = _vascular_search_assets(case)
    if outward_mm and (outward_response is None or case.vascular_volume is None):
        raise ValueError("当前算法缺少脑外血管响应，需要重新提取。")
    if outward_mm > outward_max:
        raise ValueError(f"脑外扩展不能超过已保存的 {outward_max:g} mm。")
    brain, domain, _ = _vascular_search_domain(case, search_roi)
    region = domain & (brain.inner_depth_mm <= depth_mm + 1e-4)
    saved_mask = next((mask for mask in case.masks if mask.label == OVERLAYS["vascular"][1]), None)
    if threshold is None and saved_mask is not None:
        if saved_mask.mask.shape != brain.mask.shape or not np.allclose(
            saved_mask.affine, brain.affine, rtol=0, atol=2e-4,
        ):
            raise ValueError("血管掩膜与脑掩膜不在同一网格。")
        mask, affine = region & saved_mask.mask, brain.affine
    else:
        volume = case.vascular_volume
        if volume is None:
            raise ValueError("当前病例缺少可裁剪的血管掩膜或连续响应。")
        threshold = volume.default_threshold if threshold is None else threshold
        if not math.isfinite(threshold) or threshold <= volume.min_value:
            raise ValueError("血管阈值须为有限数值并高于背景强度。")
        roi = as_closest_canonical(Nifti1Image(region.astype(np.uint8), brain.affine))
        if roi.shape != volume.shape or not np.allclose(roi.affine, volume.affine, rtol=0, atol=2e-4):
            roi = resample_from_to(roi, (volume.shape, volume.affine), order=0)
        mask, affine = (np.asarray(roi.dataobj) > 0) & (volume.data > threshold), volume.affine
    if outward_mm:
        outside = _outward_vascular_mask(case.vascular_volume, brain, outward_response, outward_mm, threshold)
        if mask.shape != outside.shape or not np.allclose(affine, brain.affine, rtol=0, atol=2e-4):
            outside_image = Nifti1Image(outside.astype(np.uint8), brain.affine)
            outside = np.asarray(resample_from_to(outside_image, (mask.shape, affine), order=0).dataobj) > 0
        mask |= outside
    voxels = int(np.count_nonzero(mask))
    if not voxels:
        raise ValueError("当前搜索深度和阈值下没有血管体素，请增加搜索深度或调低阈值。")
    mesh = surface_from_volume(mask, affine)
    if mesh.n_cells > target_faces:
        mesh = _reduce_surface(mesh, target_faces, max(mask.shape))
    return mesh, threshold, voxels


def build_vascular_3d_surface(case, threshold=None, target_faces: int = 80000) -> tuple[
    pv.PolyData, float | None, int | None
]:
    if threshold is None and case.active_vascular_method is not None:
        mesh, voxels = get_saved_vascular_surface(case)
        return mesh, None, voxels
    volume = case.vascular_volume
    if volume is None:
        raise ValueError("当前病例缺少三维血管模态影像。")
    if threshold is None:
        threshold = volume.default_threshold
    mesh = volume.build_surface(threshold, target_faces)
    threshold = float(threshold)
    return mesh, threshold, volume.voxel_count(threshold)


def load_vascular_volume(path, reference) -> VascularVolume3D:
    return VascularVolume3D.read(path, reference=reference)


def import_external_coordinates(project, case, path, coordinate_frame) -> Project:
    path = Path(path)
    reference = {"sha256": file_hash(path), "source_frame": coordinate_frame}
    if any(item.import_reference and all(item.import_reference.get(key) == value for key, value in reference.items())
           for item in project.placements):
        return project
    transform = decode_coordinate_frame(coordinate_frame, case.reference.get("surface_ras_to_scanner_ras"))
    if transform is None:
        raise ValueError("导入 surface RAS 电极时缺少 FreeSurfer 参考变换")
    placement = Placement(read_contacts(path, transform), stage="外部坐标导入",
                          import_reference={**reference, "input_to_ras_mm": transform.tolist()})
    return project.add(placement)


def import_localization_into_project(project, case, directory) -> Project:
    imported = read_localization(Path(directory), case)
    if any((row.import_reference or {}).get("localization_export_sha256") == imported.fingerprint
           for row in project.placements):
        return project
    source = imported.placement
    if source in project.placements:
        project = project.select(source.placement_id)
    else:
        source = replace(source, import_reference={
            **(source.import_reference or {}),
            "localization_export_sha256": imported.fingerprint,
            "exported_placement_id": source.placement_id,
        })
        project = project.add(source)
    envelopes = tuple(dict.fromkeys(project.envelopes + imported.envelopes))
    return replace(project, envelopes=envelopes)


def validate_signal_window(start, length, recording, channel_mapping, placement_id) -> tuple[float, float, tuple[float, float]]:
    try:
        start, length = float(start), float(length)
    except (TypeError, OverflowError) as exc:
        raise ValueError(str(exc)) from exc
    if not (math.isfinite(start) and math.isfinite(length)) or start < 0 or length <= 0:
        raise ValueError("录制窗口起点须非负，长度须大于零")
    interval = mapped_interval(recording, channel_mapping, placement_id)
    if interval is None or not interval[0] <= start < interval[1]:
        raise ValueError("起点须在当前摆位的录制区间内")
    return start, length, interval


def compute_array_preview(placement, surface, surface_id, field, first_anchors, **motion) -> tuple[Placement, float, float, int]:
    template = ArrayTemplate(*placement.array_shape, placement.pitch_mm)
    anchors = template.move(first_anchors, surface, **motion)
    fit, shift_mm, spacing_mm = template.fit(anchors, surface, surface_id, placement.photo_ids, field=field)
    contacts = tuple(replace(original, xyz_mm=estimate.xyz_mm, position_source=estimate.position_source,
                             surface_id=estimate.surface_id, reviewed=False)
                     for original, estimate in zip(placement.contacts, fit.contacts))
    preview = replace(placement, contacts=contacts, array_anchors_mm=fit.array_anchors_mm,
                      operative_field=fit.operative_field, registration=None)
    located_count = sum(contact.xyz_mm is not None for contact in contacts)
    return preview, shift_mm, spacing_mm, located_count


def _unlocalized_placeholder(placement):
    return not placement.arrays and all(contact.xyz_mm is None for contact in placement.contacts)


def next_array_prefix(placement, kind="grid") -> str:
    if kind not in ("grid", "strip"):
        raise ValueError("阵列类型无效")
    stem = "G" if kind == "grid" else "S"
    if _unlocalized_placeholder(placement):
        return stem
    existing = {contact.name for contact in placement.contacts}
    used = {array.prefix for array in placement.arrays}
    suffix = 1
    while True:
        prefix = stem if suffix == 1 else f"{stem}{suffix}"
        if prefix not in used and existing.isdisjoint(f"{prefix}{index:02}" for index in range(1, 129)):
            return prefix
        suffix += 1


def _array_template(array):
    return ArrayTemplate(array.rows, array.cols, array.pitch_mm, array.prefix)


def _array_fit(existing, array, surface_id, result):
    fitted, _, frame, shift, spacing = result
    edited = replace(
        array, surface_id=surface_id, center_mm=frame["center_mm"], row_dir_mm=frame["row_dir_mm"],
        col_dir_mm=frame["col_dir_mm"],
    )
    originals = {contact.name: contact for contact in existing}
    contacts = {}
    for name, estimate in zip(array.contact_names, fitted, strict=True):
        original = originals.get(name)
        diameter = array_contact_diameter(original, array) if original is not None else array.contact_diameter_mm
        contacts[name] = replace(
            original if original is not None else estimate,
            name=name, array_id=array.array_id, contact_diameter_mm=diameter,
            xyz_mm=estimate.xyz_mm, normal_mm=estimate.normal_mm, surface_id=estimate.surface_id,
            position_source=estimate.position_source,
            reviewed=bool(original is not None and original.xyz_mm == estimate.xyz_mm and
                          original.surface_id == estimate.surface_id and original.reviewed),
        )
    stats = {
        "max_shift_mm": shift, "max_spacing_dev_mm": spacing,
        "located_count": sum(contact.xyz_mm is not None for contact in contacts.values()),
        "contact_count": len(contacts),
    }
    return edited, contacts, stats


def place_electrode_array(placement, surface, surface_id, *, center_mm, rows, cols, pitch_mm=10.,
                          prefix=None, name="", contact_diameter_mm=2.3, silicone_thickness_mm=.65,
                          silicone_margin_mm=2.5, silicone_color="#dbeafe", silicone_opacity=.38,
                          cable_edge="right", angle_deg=0., view_up=None, view_right=None, field=None):
    if any(isinstance(value, bool) or not isinstance(value, Integral) or value < 1 for value in (rows, cols)):
        raise ValueError("阵列行列数须为正整数")
    rows, cols = int(rows), int(cols)
    if rows * cols > 128:
        raise ValueError("阵列最多有 128 个触点")
    kind = "strip" if rows == 1 or cols == 1 else "grid"
    placeholder = _unlocalized_placeholder(placement)
    existing = () if placeholder else placement.contacts
    if prefix is None:
        prefix = next_array_prefix(placement, kind)
    number = max((int(array.array_id[1:]) for array in placement.arrays), default=0) + 1
    array_id = f"A{number:02}"
    # Construct and validate the immutable array before spending time on geometry.
    names = tuple(f"{prefix}{index:02}" for index in range(1, rows * cols + 1))
    if not {contact.name for contact in existing}.isdisjoint(names):
        raise ValueError("触点前缀会产生重复编号")
    array = ElectrodeArray(
        array_id=array_id, name=name or f"{'Strip' if kind == 'strip' else 'Grid'}-{number}", prefix=prefix,
        rows=rows, cols=cols, kind=kind, pitch_mm=pitch_mm, contact_diameter_mm=contact_diameter_mm,
        silicone_thickness_mm=silicone_thickness_mm, silicone_margin_mm=silicone_margin_mm,
        silicone_color=silicone_color, silicone_opacity=silicone_opacity, cable_edge=cable_edge,
        surface_id=surface_id, angle_deg=angle_deg, contact_names=names,
    )
    result = _array_template(array).fit_from_center(
        center_mm, surface, surface_id, view_up=view_up, view_right=view_right, angle_deg=array.angle_deg, field=field,
    )
    array, contacts, stats = _array_fit((), array, surface_id, result)
    updated = replace(
        placement, contacts=existing + tuple(contacts.values()), arrays=placement.arrays + (array,),
        active_array_id=array_id, selected=names[0],
        array_shape=None if placeholder else placement.array_shape,
        pitch_mm=None if placeholder else placement.pitch_mm,
        array_anchors_mm=None if placeholder else placement.array_anchors_mm,
        cable_exit="" if placeholder else placement.cable_exit,
        registration=None if placeholder else placement.registration,
    )
    return updated, array_id, stats


def transform_electrode_array(placement, array_id, surface, surface_id, *, center_mm=None,
                              along_mm=0., across_mm=0., delta_deg=0., angle_deg=None,
                              fast_preview=False, field=None):
    array = placement.array(array_id)
    if array.locked:
        raise ValueError("阵列已锁定")
    template = _array_template(array)
    delta = normalize_angle(delta_deg if angle_deg is None else normalize_angle(angle_deg) - array.angle_deg)
    if array.center_mm is not None:
        result = template.move_from_center(
            array.center_mm, array.row_dir_mm, array.col_dir_mm, surface, surface_id,
            center_mm=center_mm, along_mm=along_mm, across_mm=across_mm, delta_deg=delta,
            field=field, fast_preview=fast_preview,
        )
    elif center_mm is not None:
        result = template.fit_from_center(
            center_mm, surface, surface_id, row_dir=array.row_dir_mm, col_dir=array.col_dir_mm,
            angle_deg=delta if array.row_dir_mm is not None or array.col_dir_mm is not None else array.angle_deg + delta,
            field=field, fast_preview=fast_preview,
        )
    else:
        raise ValueError("阵列缺少定位中心")
    array, contacts, stats = _array_fit(
        placement.contacts_for_array(array_id), replace(array, angle_deg=array.angle_deg + delta), surface_id, result,
    )
    updated = replace(
        placement.replace_array(array), contacts=tuple(contacts.get(contact.name, contact) for contact in placement.contacts),
    )
    return updated, stats


def update_electrode_array_props(placement, array_id, **changes):
    editable = {"name", "silicone_color", "silicone_opacity", "visible", "locked", "cable_edge",
                "contact_diameter_mm", "silicone_thickness_mm", "silicone_margin_mm"}
    if changes.keys() - editable:
        raise ValueError("含有不可编辑的阵列属性")
    updated = placement.replace_array(replace(placement.array(array_id), **changes))
    if "contact_diameter_mm" in changes:
        array = updated.array(array_id)
        names = set(array.contact_names)
        updated = replace(updated, contacts=tuple(
            replace(contact, contact_diameter_mm=array.contact_diameter_mm) if contact.name in names else contact
            for contact in updated.contacts
        ))
    return updated


def remove_electrode_array(placement, array_id):
    names = set(placement.array(array_id).contact_names)
    arrays = tuple(array for array in placement.arrays if array.array_id != array_id)
    contacts = tuple(contact for contact in placement.contacts if contact.name not in names)
    shape = placement.array_shape
    if not arrays and shape is not None and math.prod(shape) != len(contacts):
        shape = None
    active_id = placement.active_array_id if placement.active_array_id != array_id else (arrays[0].array_id if arrays else None)
    selected = placement.selected
    if selected in names:
        selected = next((array.contact_names[0] for array in arrays if array.array_id == active_id), "")
    return replace(
        placement, contacts=contacts or (Contact("G01", None, None, "unavailable", "unavailable"),),
        arrays=arrays, active_array_id=active_id, selected=selected, array_shape=shape,
    )


def duplicate_electrode_array(placement, array_id, surface, surface_id, *, offset_mm=12., field=None):
    array = placement.array(array_id)
    if array.center_mm is None:
        raise ValueError("阵列缺少定位中心")
    # Obtain the destination frame by transporting the current orientation.
    result = _array_template(array).move_from_center(
        array.center_mm, array.row_dir_mm, array.col_dir_mm, surface, surface_id, along_mm=offset_mm, field=field,
    )
    prefix = next_array_prefix(placement, array.kind)
    number = max(int(item.array_id[1:]) for item in placement.arrays) + 1
    new_id = f"A{number:02}"
    names = tuple(f"{prefix}{index:02}" for index in range(1, len(array.contact_names) + 1))
    copy = replace(array, array_id=new_id, prefix=prefix, name=f"{array.name} ({new_id})",
                   locked=False, contact_names=names)
    copy, contacts, stats = _array_fit((), copy, surface_id, result)
    updated = replace(placement, arrays=placement.arrays + (copy,), contacts=placement.contacts + tuple(contacts.values()),
                      active_array_id=new_id, selected=names[0])
    return updated, new_id, stats


def detect_array_overlaps(placement, *, min_clearance_mm=None) -> list[dict]:
    clearance = None if min_clearance_mm is None else finite_number(min_clearance_mm, "触点最小距离")
    if clearance is not None and clearance < 0:
        raise ValueError("触点最小距离须为非负数")
    localized = []
    for array in placement.arrays:
        contacts = [contact for contact in placement.contacts_for_array(array.array_id) if contact.xyz_mm is not None]
        if contacts:
            localized.append((
                array.array_id, [contact.name for contact in contacts], np.array([contact.xyz_mm for contact in contacts]),
                np.array([array_contact_diameter(contact, array) for contact in contacts]),
            ))
    overlaps = []
    for (left_id, left_names, left_xyz, left_d), (right_id, right_names, right_xyz, right_d) in combinations(localized, 2):
        distances = np.linalg.norm(left_xyz[:, None] - right_xyz[None, :], axis=2)
        limit = np.maximum(left_d[:, None] + right_d[None, :], 3.) if clearance is None else clearance
        left, right = np.nonzero(distances < limit)
        if len(left):
            overlaps.append({
                "array_a": left_id, "array_b": right_id, "min_distance_mm": float(distances.min()),
                "contacts": [(left_names[i], right_names[j]) for i, j in zip(left, right)],
            })
    return overlaps


def build_array_visuals(
    placement, array_id, surface=None, *, include_gizmo=False, preview: bool = False,
) -> ElectrodeArrayVisuals:
    array = placement.array(array_id)
    return make_array_visuals(
        array, placement.contacts_for_array(array_id), surface, include_gizmo=include_gizmo, preview=preview,
    )
