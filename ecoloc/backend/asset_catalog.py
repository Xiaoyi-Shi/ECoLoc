"""Discover registered case assets and prepare read-only anatomical previews."""

from dataclasses import dataclass, replace
import json
from pathlib import Path
import re

import nibabel as nib
import numpy as np

from .case import Case, Layer, MeasurementSurface, case_asset_path, load_reference_volume, load_world_mesh
from .imaging import MaskVolume, affine_ok, same_grid
from .placement import finite_number
from .slices import SliceRenderer
from .vascular_3d import VascularVolume3D
from .ventricles import VENTRICLE_MASK_LABEL


NATIVE = "native_space"
MNI = "mni_1mm"
SPACE_LABELS = {NATIVE: "原始定位空间", MNI: "MNI 1 mm（只读预览）"}
MODALITY_LABELS = {"t1": "T1", "t1ce": "T1ce", "t2": "T2", "flair": "FLAIR"}
OVERLAYS = {
    "brain": ("brain_mask", "脑掩膜", (139, 176, 220)),
    "tumor": ("tumor_mask", "病灶掩膜", (235, 175, 110)),
    "tumor_core": ("tumor_core_mask", "肿瘤核心", (255, 146, 124)),
    "enhancing_tumor": ("enhancing_tumor_mask", "增强肿瘤", (253, 218, 100)),
    "vascular_search": ("vascular_search_mask", "血管搜索范围", (138, 215, 154)),
    "vascular_exclusion": ("vascular_exclusion_mask", "血管排除范围", (228, 147, 223)),
    "vascular": (None, "血管掩膜", (115, 218, 224)),
    "ventricles": ("ventricles_mask", VENTRICLE_MASK_LABEL, (96, 165, 250)),
}
VASCULAR_OVERLAY_FIELD = {
    "vascular": "mask", "vascular_search": "search_roi", "vascular_exclusion": "excluded_regions",
}
VASCULAR_LABELS = {"oof": "OOF", "rorpo": "RORPO", "vesselfm": "vesselFM"}


@dataclass(frozen=True)
class VascularAssets:
    mask: Path | None
    surface: Path | None
    volume: Path | None
    default_threshold: float | None = None
    search_roi: Path | None = None
    excluded_regions: Path | None = None
    unclipped_probability: Path | None = None
    outward_response: Path | None = None
    outward_margin_mm: float | None = None


@dataclass(frozen=True)
class SpaceAssets:
    reference: Path
    modalities: dict[str, Path]
    overlays: dict[str, Path]
    vascular: dict[str, VascularAssets]


@dataclass(frozen=True)
class AssetCatalog:
    spaces: dict[str, SpaceAssets]
    source_kinds: dict[str, str]
    default_method: str | None
    native_to_mni: Path | None


def _existing(root, relative):
    path = case_asset_path(root, relative)
    return path if path.is_file() else None


def _metadata(path):
    data = json.loads(path.read_text(encoding="utf-8-sig")) if path else {}
    if not isinstance(data, dict):
        raise ValueError(f"资产清单必须是 JSON 对象：{path.name}")
    return data


def _positive_outward_margin_mm(value):
    try:
        margin = finite_number(value, "脑外血管响应范围")
    except (ValueError, OverflowError):
        return None
    return margin if margin > 0 else None


def _discover_space(root, space, reference, methods):
    modalities = {}
    for modality in MODALITY_LABELS:
        path = _existing(root, f"{space}/{modality}.nii.gz")
        if path is not None:
            modalities[modality] = path
    overlays = {}
    for overlay_id, (filename, _, _) in OVERLAYS.items():
        if filename is not None:
            path = _existing(root, f"{space}/{filename}.nii.gz")
            if overlay_id in {"vascular_search", "vascular_exclusion"}:
                path = _existing(root, f"vascular/{space}/{filename}.nii.gz") or path
            if path is not None:
                overlays[overlay_id] = path
    vascular = {}
    for method, definition in methods.items():
        directory = f"vascular/{space}/{method}"
        mask = _existing(root, f"{directory}/mask.nii.gz")
        surface = _existing(root, f"{directory}/surface.vtp")
        if mask is not None or surface is not None:
            definition = definition if isinstance(definition, dict) else {}
            probability = outward_response = outward_margin_mm = None
            if space == NATIVE:
                relative = definition.get("unclipped_probability")
                probability = _existing(root, relative or f"{directory}/probability-unclipped.nii.gz")
                outward_response = _existing(root, f"{directory}/vesselness-outward.nii.gz")
                provenance_path = _existing(root, f"{directory}/provenance.json")
                try:
                    provenance = _metadata(provenance_path)
                except (OSError, ValueError):
                    provenance = {}
                outward_margin_mm = (
                    _positive_outward_margin_mm(provenance.get("outward_margin_mm"))
                    or _positive_outward_margin_mm(definition.get("outward_margin_mm"))
                )
            vascular[method] = VascularAssets(
                mask, surface, _existing(root, f"{directory}/vesselness.nii.gz"), definition.get("default_threshold"),
                _existing(root, f"{directory}/search-roi.nii.gz"),
                _existing(root, f"{directory}/excluded-regions.nii.gz"),
                probability,
                outward_response,
                outward_margin_mm,
            )
    return SpaceAssets(reference, modalities, overlays, vascular)


def discover_case_assets(root, reference, manifest):
    """Adapt the existing native_space, mni_1mm and vascular bundle layout."""
    vascular_path = _existing(root, "vascular/manifest.json")
    vascular_data = _metadata(vascular_path)
    methods = vascular_data.get("methods", {})
    if not isinstance(methods, dict) or any(not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", key) for key in methods):
        raise ValueError("血管算法清单包含无效名称")
    native = _discover_space(root, NATIVE, reference, methods)
    native_overlays = dict(native.overlays)
    for key in ("brain", "tumor", "vascular", "ventricles"):
        if key in manifest:
            path = case_asset_path(root, manifest[key])
            if not (key == "vascular" and manifest.get("vascular_volume_override")
                    and any(path == result.mask for result in native.vascular.values())):
                native_overlays[key] = path
    spaces = {NATIVE: replace(native, overlays=native_overlays)}
    transform_dir = "transforms"
    metadata = _metadata(_existing(root, f"{transform_dir}/manifest.json"))
    mni_path = metadata.get("mni_reference")
    if mni_path is not None:
        mni_reference = _existing(root, mni_path)
    else:
        mni_reference = _existing(root, f"{MNI}/{reference.name}") or _existing(root, f"{MNI}/t1ce.nii.gz")
    transform = None
    if mni_reference is not None:
        if "reference" in metadata and case_asset_path(root, metadata["reference"]) != reference:
            raise ValueError("MNI 点变换与病例的原始参考影像不一致")
        if metadata.get("units", "mm") != "mm":
            raise ValueError("MNI 点变换须以毫米为单位")
        transform_name = metadata.get("native_to_mni", "native_scanner_ras_to_mni_ras.txt")
        transform = _existing(root, Path(transform_dir) / transform_name)
        if transform is not None:
            spaces[MNI] = _discover_space(root, MNI, mni_reference, methods)
    if not (native.modalities or native.overlays or native.vascular or "ventricles" in native_overlays or MNI in spaces):
        return None

    provenance = _metadata(_existing(root, "qc/provenance.json")).get("modalities", {})
    if not isinstance(provenance, dict):
        raise ValueError("模态来源记录须为 JSON 对象")
    source_kinds = {
        key: value["kind"] for key, value in provenance.items()
        if isinstance(value, dict) and value.get("kind") in ("acquired", "synthetic")
    }
    method = vascular_data.get("selected_method")
    if method is not None and (not isinstance(method, str) or method not in native.vascular):
        raise ValueError("血管清单的默认算法缺少原始空间结果")
    if manifest.get("vascular_volume_override"):
        method = None
    elif method is None:
        method = "vesselfm" if "vesselfm" in native.vascular else next(iter(native.vascular), None)
    return AssetCatalog(spaces, source_kinds, method, transform)


def _space_assets(case, space):
    if space == NATIVE:
        return case.assets.spaces[NATIVE] if case.assets else None
    if case.assets is None or space not in case.assets.spaces:
        raise ValueError(f"当前病例没有浏览空间：{space}")
    return case.assets.spaces[space]


def _reference_image(case, space, assets):
    reference = case.reference_image if space == NATIVE else load_reference_volume(assets.reference)
    if reference is None:
        raise ValueError("当前病例缺少参考影像")
    return reference


def _aligned_image(path, reference, label):
    image = load_reference_volume(path)
    if not same_grid(image, reference):
        raise ValueError(f"{label} 与其浏览空间的参考网格不一致")
    return image


def _read_overlay(path, reference, label, *, allow_intensity=False):
    image = _aligned_image(path, reference, label)
    values = np.asarray(image.dataobj)
    if np.iscomplexobj(values) or not np.isfinite(values).all():
        raise ValueError(f"{label} 含无效体素")
    if not allow_intensity and np.any((values != 0) & (values != 1)):
        raise ValueError(f"{label} 须为二值掩膜")
    return values > 0


def get_case_assets(case):
    """Return the browser-facing inventory without loading image data."""
    if case.assets is None:
        return {"modalities": [], "vascular_methods": [], "overlays": [], "spaces": []}
    native = case.assets.spaces[NATIVE]
    reference_modality = next(
        (key for key, path in native.modalities.items() if path == native.reference), None,
    )
    kinds = case.assets.source_kinds
    return {
        "modalities": [
            {"id": "reference", "label": "参考影像", "source_kind": kinds.get(reference_modality, "unknown")},
            *({"id": key, "label": MODALITY_LABELS[key], "source_kind": kinds.get(key, "unknown")}
              for key in native.modalities),
        ],
        "vascular_methods": [{"id": key, "label": VASCULAR_LABELS.get(key, key.title())}
                             for key in native.vascular],
        "overlays": [{"id": key, "label": label}
                     for key, (_, label, _) in OVERLAYS.items() if key in native.overlays
                     or (key in VASCULAR_OVERLAY_FIELD
                         and any(getattr(item, VASCULAR_OVERLAY_FIELD[key]) is not None
                                 for item in native.vascular.values()))],
        "spaces": [{"id": key, "label": SPACE_LABELS[key]} for key in case.assets.spaces],
        "active_vascular_method": case.active_vascular_method,
    }


def build_asset_slice_renderer(case, modality="reference", overlay_ids=(), window=None, space=NATIVE):
    """Build slices and mask outlines on one registered grid."""
    assets = _space_assets(case, space)
    reference = _reference_image(case, space, assets)
    image = reference
    if modality != "reference":
        path = assets.modalities.get(modality) if assets else None
        if path is None:
            raise ValueError(f"当前浏览空间没有影像模态：{modality}")
        image = _aligned_image(path, reference, MODALITY_LABELS[modality])

    loaded_masks = {}
    if space == NATIVE:
        loaded_masks = {volume.label: volume for volume in case.masks}
        if case.brain is not None:
            loaded_masks[OVERLAYS["brain"][1]] = case.brain
    static_masks = []
    for key in dict.fromkeys(overlay_ids):
        if key not in OVERLAYS:
            raise ValueError(f"未知掩膜图层：{key}")
        _, label, color = OVERLAYS[key]
        if label in loaded_masks:
            mask = loaded_masks[label].mask
        else:
            path = assets.overlays.get(key) if assets else None
            if key in VASCULAR_OVERLAY_FIELD and assets and case.active_vascular_method:
                result = assets.vascular.get(case.active_vascular_method)
                method_path = getattr(result, VASCULAR_OVERLAY_FIELD[key], None)
                path = method_path if key == "vascular" else method_path or path
            if path is None:
                raise ValueError(f"当前浏览空间没有掩膜图层：{label}")
            mask = _read_overlay(path, reference, label, allow_intensity=key == "brain")
        static_masks.append((label, mask, color))
    return SliceRenderer(image, static_masks, window=window)


def _named_vascular(assets, method):
    if assets is None or method not in assets.vascular:
        raise ValueError(f"当前浏览空间没有已保存的血管算法：{method}")
    return assets.vascular[method]


def _preview_mesh(path, reference):
    mesh = load_world_mesh(path, "scanner-ras")
    voxels = nib.affines.apply_affine(np.linalg.inv(reference.affine), mesh.points)
    # Some interpolated isosurfaces extend beyond sample centres at the field-of-view boundary.
    if np.any(voxels < -1.001) or np.any(voxels > np.asarray(reference.shape) + .001):
        raise ValueError("已保存的表面超出对应参考影像的范围")
    return mesh


def _load_vascular_result(result, reference):
    label = OVERLAYS["vascular"][1]
    mask = MaskVolume.read(result.mask, label, reference=reference) if result.mask is not None else None
    mesh = _preview_mesh(result.surface, reference) if result.surface is not None else mask.surface()
    return mesh, mask


def get_saved_vascular_surface(case, method=None, *, space=NATIVE):
    """Read the saved VTP or reconstruct the surface from its saved binary mask."""
    assets = _space_assets(case, space)
    method = method if method is not None else case.active_vascular_method
    if method is not None and (space != NATIVE or method != case.active_vascular_method):
        result = _named_vascular(assets, method)
        mesh, mask = _load_vascular_result(result, _reference_image(case, space, assets))
    elif space == NATIVE:
        mask = next((item for item in case.masks if item.label == OVERLAYS["vascular"][1]), None)
        mesh = next((layer.mesh for layer in case.layers if layer.layer_id == "vascular_surface"), None)
        if mesh is None:
            mesh = next((layer.mesh for layer in case.layers if layer.layer_id == "vascular"), None)
        if mesh is None and mask is not None:
            mesh = mask.surface()
    else:
        mesh, mask = None, None
    if mesh is None:
        raise ValueError("当前病例没有已保存的血管表面或掩膜")
    return mesh, int(np.count_nonzero(mask.mask)) if mask is not None else None


def select_vascular_method(case, method) -> Case:
    """Select saved native assets while retaining the placement and its reference."""
    assets = _space_assets(case, NATIVE)
    result = _named_vascular(assets, method)
    if method == case.active_vascular_method:
        return case
    reference = _reference_image(case, NATIVE, assets)
    mesh, mask = _load_vascular_result(result, reference)
    volume = None
    if result.volume is not None:
        volume = VascularVolume3D(
            _aligned_image(result.volume, reference, "血管增强影像"),
            default_threshold=result.default_threshold,
        )
    label = OVERLAYS["vascular"][1]
    masks = tuple(item for item in case.masks if item.label != label)
    layers = tuple(layer for layer in case.layers if layer.layer_id not in {"vascular", "vascular_surface"})
    measurements = tuple(item for item in case.measurement_surfaces if item.layer_id != "vascular_surface")
    if mask is not None:
        masks += (mask,)
    elif not mesh.n_open_edges and mesh.is_manifold:
        measurements += (MeasurementSurface("vascular_surface", "血管表面", mesh),)
    return replace(
        case, masks=masks, layers=(*layers, Layer("vascular", label, mesh, "#7bcfd0", .62)),
        measurement_surfaces=measurements, vascular_volume=volume, active_vascular_method=method,
    )


def transform_view_points(case, points, target_space):
    """Map native scanner RAS+ points into the requested preview space."""
    _space_assets(case, target_space)
    points = np.asarray(points, dtype=float)
    if points.shape == (0,):
        return []
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError("浏览坐标须为有限的三维 RAS 点")
    if target_space == NATIVE:
        return points.tolist()
    transform = affine_ok(np.loadtxt(case.assets.native_to_mni))
    return nib.affines.apply_affine(transform, points).tolist()


def get_case_preview_point(case):
    """Return the native reference center for a preview with no placed contact."""
    reference = _reference_image(case, NATIVE, None)
    center = (np.asarray(reference.shape, dtype=float) - 1) / 2
    return tuple(nib.affines.apply_affine(reference.affine, center).tolist())
