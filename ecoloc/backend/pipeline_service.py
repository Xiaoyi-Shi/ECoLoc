"""Validate, schedule, and atomically publish local MRI preprocessing jobs."""

from contextlib import ExitStack, suppress
from fnmatch import fnmatchcase
import hashlib
from importlib.util import find_spec
from itertools import product
import json
import os
from pathlib import Path
import re
import shutil
import signal
import stat
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Condition, Event, Lock, Thread
from uuid import uuid4
from zipfile import BadZipFile
from zlib import error as ZlibError

import nibabel as nib
from nibabel.filebasedimages import ImageFileError
from nibabel.processing import resample_from_to
import numpy as np
from scipy.io import loadmat

from .asset_catalog import MNI
from .case import (
    _case_manifest_lock, case_asset_path, file_hash, load_manifest, load_reference_volume, load_world_mesh, tumor_mask,
)
from .container_providers import CAPABILITIES, LEGACY_FLAGS, ProviderResolver, provider_info
from .docker_runner import CONTROL, DockerRunner, EXECUTABLE, M2FTRANS_CHECKPOINT, M2FTRANS_IMAGE, VASCULAR_IMAGE
from .imaging import (
    DEFAULT_ENVELOPE_CLOSING_MM, DEFAULT_ENVELOPE_SMOOTH_MM, MaskVolume, affine_ok, envelope_surface,
    read_fs_surface, same_grid,
)
from .import_service import check_hd_bet_weights, match_volume_suffix, sanitize_case_label
from .input_inventory import (
    DICOM_SCRIPT, MASK_MODALITIES, PATIENT_OUTPUT_DIRECTORIES, SOURCE_KINDS, input_inventory, local_path,
    patient_input_inventory, patient_volume_files, stage_dicom_source, volume_item,
)
from .job_store import JobStore
from .model_registry import MODELS, ModelDownloadCancelled, ModelRegistry, disk_sha256
from .parcellation import discover_fs_annots
from .placement import atomic_json, write_json
from .runtime_config import MNI_TEMPLATE, RuntimeConfig, config_path, path_exists, update_saved
from .vascular_3d import VascularVolume3D
from .ventricles import (
    ENVELOPE_ASEG_LABELS, NATIVE_VENTRICLES_MASK, NATIVE_VENTRICLES_SURFACE, extract_ventricles_from_aseg,
    write_ventricle_assets,
)


MODALITY_ORDER = ("t1", "t1ce", "t2", "flair")
MODALITIES = set(MODALITY_ORDER)
WILDCARD_MODALITY_PRIORITY = ("t1ce", "flair", "t2", "t1")
DEFAULT_WILDCARD_PATTERNS = {"t1": "*T1*.nii.gz", "t1ce": "*T1ce*.nii.gz", "t2": "*T2*.nii.gz",
                             "flair": "*FLAIR*.nii.gz"}
STAGES = {
    "dicom_convert": "DICOM 转换（dcm2niix）",
    "eclare": "厚扫超分重建（ECLARE）",
    "supersynth": "缺失模态补齐（SuperSynth）",
    "register": "统一至患者工作网格",
    "brain_extract": "脑提取（本机 HD-BET）",
    "tumor_m2ftrans": "肿瘤分割与脑提取（M2FTrans）",
    "vascular": "血管提取",
    "recon_all_clinical": "皮层重建（recon-all-clinical）",
    "envelope": "默认电极贴合面（ASEG / 脑掩膜）",
    "mni": "MNI 1 mm 预览",
    "publish": "验证并发布病例包",
}
DICOM_ID = re.compile(r"dicom:[0-9.]{1,64}")
MNI_TEMPLATE_REQUIRED = "需要本地 MNI152NLin2009cAsym 1 mm 模板。"
TUMOR_REGIONS = {
    "tumor_mask": (1, 2, 4), "tumor_core_mask": (1, 4), "enhancing_tumor_mask": (4,),
}
T1CE_WORKFLOW = "t1ce_supersynth"
MULTI_SEQUENCE_WORKFLOW = "multi_sequence"
TWO_STAGE_WORKFLOW = "two_stage"
STAGE1_STEPS = {"dicom_convert", "eclare", "supersynth", "register"}
STAGE1_QC_LOG = "第一步患者空间影像定稿完成，等待人工质控确认后继续第二步。"
BATCH_LIMIT = 200
LARGE_VOLUME_VOXELS = 16_000_000
SYNTH_FILES = {"t1": "SynthT1.mgz", "t2": "SynthT2.mgz", "flair": "SynthFLAIR.mgz"}
MODEL_MANUAL_FALLBACK = "自动下载失败，请点击官方链接手动下载所需文件，并通过本页「本地导入」完成校验安装。"


def _model_download_state(state="idle", **updates):
    return {"state": state, "current_file": "", "file_index": 0, "file_count": 0,
            "downloaded_bytes": 0, "total_bytes": None, "percent": None, "error": "", "manual_hint": "", **updates}


class _Cancelled(Exception):
    pass


class _BatchValidationError(ValueError):
    def __init__(self, errors):
        self.errors = errors
        super().__init__("批次验证失败：" + json.dumps(errors, ensure_ascii=False))


def _job_config(job):
    config = job.get("config")
    if isinstance(config, str):
        try:
            config = json.loads(config)
        except ValueError:
            return {}
    return config if isinstance(config, dict) else {}


def _public_job(job):
    config = _job_config(job)
    public = {key: value for key, value in job.items() if key != "config"}
    defaults = {"label": "", "batch_label": "", "input_path": "", "output_dir": "", "workflow": None, "reference": None,
                "vascular_method": None, "batch_id": None}
    lists = ("steps", "vascular_methods")
    if config.get("workflow") == TWO_STAGE_WORKFLOW:
        defaults["stage1_dir"] = ""
        lists += ("eclare_modalities",)
        public["pause_after_stage1"] = config.get("pause_after_stage1") is True
    for key, default in defaults.items():
        value = config.get(key)
        public[key] = value if isinstance(value, str) else default
    for key in lists:
        values = config.get(key)
        public[key] = [value for value in values if isinstance(value, str)] if isinstance(values, list) else []
    if not public["vascular_methods"] and public["vascular_method"]:
        public["vascular_methods"] = [public["vascular_method"]]
    return public


def _normalize_output_dir(raw_output_dir, pipeline_root):
    if raw_output_dir is None:
        return None
    if not isinstance(raw_output_dir, str):
        raise ValueError("输出目录须为文字形式的本机绝对路径。")
    text = raw_output_dir.strip()
    if not text:
        return None
    if len(text) >= 2 and text.startswith('"') and text.endswith('"'):
        text = text[1:-1]
    path = Path(text)
    if "\0" in text or text.startswith(("\\\\", "//")) or not path.is_absolute() or ":" in text[len(path.anchor):]:
        raise ValueError("输出目录须为本机绝对路径。网络路径和设备路径不可用。")

    anchor = component = Path(path.anchor)
    try:
        for part in path.parts:
            component = component.parent if part == ".." else component / part
            try:
                info = component.lstat()
            except FileNotFoundError:
                if component == anchor:
                    raise
                continue
            if stat.S_ISLNK(info.st_mode) or getattr(info, "st_reparse_tag", 0) == stat.IO_REPARSE_TAG_MOUNT_POINT:
                raise ValueError(f"输出目录不得经过符号链接或目录联接：{component}")
            if not stat.S_ISDIR(info.st_mode):
                raise ValueError(f"输出路径须指向目录：{component}")
        resolved = component.resolve()
    except (OSError, RuntimeError) as exc:
        raise ValueError(f"无法访问输出目录：{path}") from exc
    if str(resolved).startswith(("\\\\", "//")) or resolved.is_relative_to(pipeline_root / ".pipeline"):
        raise ValueError("输出目录不得位于网络路径或流水线暂存目录（.pipeline）内。")
    return resolved


def _remove_abandoned_directories(root, *, prefix=""):
    with suppress(OSError, RuntimeError):
        if root.resolve() != root:
            return
        for path in root.iterdir():
            with suppress(OSError, RuntimeError):
                if path.name.startswith(prefix) and path.is_dir() and path.resolve() == path:
                    shutil.rmtree(path)


def _vascular_selection(config, capabilities):
    available = [item["id"] for item in capabilities if item["available"]]
    requested = config.get("vascular_methods")
    if requested is None:
        method = config.get("vascular_method")
        if method:
            requested = [method]
        elif "vesselfm" in available:
            requested = ["vesselfm"]
        elif "frangi" in available:
            requested = ["frangi"]
        else:
            requested = available[:1]
    if requested == "all":
        requested = available
    if not isinstance(requested, list) or not requested:
        raise ValueError("请选择至少一种可用的血管算法，或使用 all。")
    if any(not isinstance(method, str) or method not in available for method in requested):
        raise ValueError("所选血管算法不可用。")
    return list(dict.fromkeys(requested))


def _usable_input(item):
    if item["format"] == "dicom":
        return item.get("convertible", False)
    shape = item.get("shape") or ()
    return len(shape) == 3 and min(shape) > 0


def _existing_case_manifest(path):
    return next((str(candidate) for candidate in (path / "ecoloc/case.json", path / "case.json")
                 if candidate.is_file()), None)


def _patient_summary(path, inventory, *, flat=False):
    items = inventory["items"]
    warnings = list(inventory["warnings"])
    source_rank = {"acquired": 0, "unknown": 1, "derived": 2, "synthetic": 3}
    fields = ("id", "path", "label", "format", "source_kind", "spacing", "max_spacing_mm", "scan_thickness_class")
    found = {}
    for modality in MODALITY_ORDER:
        candidates = [item for item in items if item["modality"] == modality and _usable_input(item)]
        if candidates:
            best = min(candidates, key=lambda item: (source_rank[item["source_kind"]], item["max_spacing_mm"] or float("inf")))
            found[modality] = {field: best[field] for field in fields}
            warnings.extend(best["warnings"])
    acquired_t1ce = found.get("t1ce", {}).get("source_kind") == "acquired"
    only_t1ce = "t1ce" in found and all(
        key == "t1ce" or item["source_kind"] in {"derived", "synthetic"} for key, item in found.items()
    )
    guided = flat or only_t1ce
    missing = [key for key in MODALITY_ORDER if key not in found]
    thick = [key for key, item in found.items() if item["scan_thickness_class"] == "thick"]
    if missing and not guided:
        warnings.append(f"缺少可用模态：{', '.join(missing)}。")
    if thick:
        warnings.append(f"体素最大间距超过 2 mm，需复核：{', '.join(thick)}。")
    if guided and not acquired_t1ce:
        warnings.append("请确认 T1ce 为实采增强影像。")
    if guided and found["t1ce"]["format"] == "dicom":
        warnings.append("单序列 SuperSynth 流程需要先将 T1ce 转为 NIfTI。")
    if not found:
        warnings.append("没有可用且已识别的结构影像模态。")

    label = path.name[:-len(match_volume_suffix(path.name))] if flat else path.name
    return {"patient_key": path.name, "label": label, "input_path": str(path), "items": items,
            "modalities_found": found, "missing_modalities": missing, "thick_modalities": thick,
            "has_dicom": inventory.get("has_dicom", False), "has_acquired_t1ce": acquired_t1ce,
            "suggested_workflow": T1CE_WORKFLOW if guided else MULTI_SEQUENCE_WORKFLOW,
            "suggested_reference": next(iter(found), None),
            "qc_status": "blocked" if not found else ("needs_review" if warnings else "ready"),
            "warnings": list(dict.fromkeys(warnings)), "existing_case_manifest": None if flat else _existing_case_manifest(path)}


def _wildcard_patient_summary(path, tokens_by_modality):
    matches = {modality: [] for modality in MODALITY_ORDER}
    fields = ("id", "path", "format", "shape", "spacing", "max_spacing_mm", "scan_thickness_class", "source_kind",
              "warnings")
    files = sorted(patient_volume_files(path), key=lambda file: (file.as_posix().casefold(), file.as_posix()))
    for file in files:
        rel_path = file.relative_to(path).as_posix()
        name, relative_name = file.name.lower(), rel_path.lower()
        for modality in WILDCARD_MODALITY_PRIORITY:
            if any(fnmatchcase(relative_name if "/" in token else name, token) for token in tokens_by_modality[modality]):
                item = volume_item(file)
                matches[modality].append({**{field: item[field] for field in fields}, "name": file.name,
                                          "rel_path": rel_path, "valid": _usable_input(item)})
                break

    valid_matches = {modality: [item for item in items if item["valid"]] for modality, items in matches.items()}
    matched_file_count = sum(map(len, matches.values()))
    missing = [modality for modality, items in valid_matches.items() if tokens_by_modality[modality] and not items]
    ambiguous = [modality for modality, items in matches.items() if len(items) > 1]
    thick = [modality for modality, items in valid_matches.items()
             if any(item["scan_thickness_class"] == "thick" for item in items)]
    only_t1ce = (matched_file_count == len(matches["t1ce"])
                 and sum(item["format"] == "nifti" for item in valid_matches["t1ce"]) == 1)
    if not matched_file_count:
        status = "empty"
    elif ambiguous or matched_file_count != sum(map(len, valid_matches.values())):
        status = "ambiguous"
    elif missing:
        status = "missing"
    else:
        status = "complete"
    return {"patient_key": path.name, "label": path.name, "input_path": str(path), "matches": matches,
            "matched_file_count": matched_file_count, "missing_modalities": missing,
            "ambiguous_modalities": ambiguous, "thick_modalities": thick, "status": status,
            "suggested_workflow": T1CE_WORKFLOW if only_t1ce else MULTI_SEQUENCE_WORKFLOW,
            "suggested_reference": next((modality for modality, items in valid_matches.items() if items), None),
            "existing_case_manifest": _existing_case_manifest(path)}


def _volume_values(image, *, dtype=None):
    proxy = image.dataobj
    if (dtype is np.float32 and isinstance(proxy, nib.arrayproxy.ArrayProxy)
            and proxy.dtype.kind == "f" and proxy.dtype.itemsize == 8
            and np.prod(image.shape) > LARGE_VOLUME_VOXELS):
        # Read compressed float64 data in contiguous slabs through one file handle.
        # This avoids allocating the entire float64 volume alongside the float32 copy.
        values = np.empty(image.shape, dtype=dtype, order=proxy.order)
        axis = 2 if proxy.order == "F" else 0
        plane_size = values.size // image.shape[axis]
        slab_size = max(1, 2_000_000 // plane_size)
        spec = (proxy.shape, proxy.dtype, proxy.offset, proxy.slope, proxy.inter)
        with nib.openers.ImageOpener(proxy.file_like, keep_open=True) as stream:
            reader = nib.arrayproxy.ArrayProxy(stream, spec, order=proxy.order)
            for start in range(0, image.shape[axis], slab_size):
                slices = [slice(None)] * 3
                slices[axis] = slice(start, start + slab_size)
                values[tuple(slices)] = reader[tuple(slices)]
        return values
    return np.asarray(proxy, dtype=dtype)


def _write_volume(source, destination, *, dtype=None):
    image = load_reference_volume(source)
    values = _volume_values(image, dtype=dtype)
    if not np.isfinite(values).all():
        raise ValueError(f"{Path(source).name} 含无效强度或掩膜体素。")
    output = nib.Nifti1Image(values, image.affine, dtype=values.dtype)
    output.header.set_xyzt_units("mm")
    nib.save(output, destination)
    return image


def _working_grid(image, spacing):
    linear = image.affine[:3, :3]
    directions = linear / nib.affines.voxel_sizes(image.affine)
    if not np.allclose(directions.T @ directions, np.eye(3), atol=1e-6):
        # Remove shear while preserving the closest orientation and the full physical coverage.
        u, _, vh = np.linalg.svd(directions)
        directions = u @ vh
    basis = directions * spacing
    corners = np.array(list(product(*[(0, size - 1) for size in image.shape])))
    offsets = corners @ np.linalg.solve(basis, linear).T
    low = offsets.min(axis=0)
    span = offsets.max(axis=0) - low
    shape = tuple(int(size) for size in np.ceil(np.round(span, 8)) + 1)
    return shape, nib.affines.from_matvec(basis, image.affine[:3, 3] + basis @ low)


def _scaled_mm(image):
    scale = np.diag([*nib.affines.voxel_sizes(image.affine), 1.])
    if np.linalg.det(image.affine[:3, :3]) > 0:
        scale[0, 0] *= -1
        scale[0, 3] = -scale[0, 0] * (image.shape[0] - 1)
    return scale


def _flirt_to_ras(matrix, moving, fixed):
    return affine_ok(fixed.affine @ np.linalg.inv(_scaled_mm(fixed)) @ matrix @ _scaled_mm(moving)
                     @ np.linalg.inv(moving.affine))


def _warp_volume(source, reference, ras, target, *, mask):
    image = load_reference_volume(source)
    values = np.asarray(image.dataobj, dtype=np.uint8 if mask else np.float32)
    world = nib.Nifti1Image(values, ras @ image.affine)
    result = resample_from_to(world, (reference.shape, reference.affine), order=0 if mask else 1)
    result.header.set_xyzt_units("mm")
    nib.save(result, target)
    return result


def _m2ftrans_files(root, reference):
    qc = json.loads(case_asset_path(root, "qc.json").read_text(encoding="utf-8-sig"))
    if not isinstance(qc, dict) or qc.get("registration_center") != reference:
        raise ValueError("参考序列须与 M2FTrans 配准中心一致，请核对结果目录中的 qc.json。")
    if not isinstance(qc.get("input_sha256", {}), dict):
        raise ValueError("M2FTrans 输入哈希记录无效。")
    brain = case_asset_path(root, "brain_mask_native.nii.gz")
    if not brain.is_file():
        brain = case_asset_path(root, f"mni_affine_composed/qc/native_{reference}_brain_mask.nii.gz")
    labels = case_asset_path(root, "segmentation_native.nii.gz")
    if not brain.is_file() or not labels.is_file():
        raise ValueError("M2FTrans 结果缺少原始空间脑掩膜或肿瘤标签。请选择含这些文件的结果目录。")
    return qc, {"brain_mask": brain, "tumor_labels": labels}


def _m2ftrans_affines(root, reference, moving):
    paths = {}
    for key in moving:
        path = case_asset_path(root, f"work/transformations/{key}/1_M_co__{reference}__{key}.mat")
        if path.is_file():
            paths[key] = path
    mni = root / "mni_affine_composed"
    qc_path = case_asset_path(root, "mni_affine_composed/qc.json")
    if qc_path.is_file():
        qc = json.loads(qc_path.read_text(encoding="utf-8-sig"))
        if (isinstance(qc, dict) and qc.get("registration_reference") == reference
                and qc.get("standard_space") == "MNI152NLin2009cAsym"
                and qc.get("transform")):
            path = case_asset_path(mni, qc["transform"])
            if path.is_file() and path.is_relative_to(root):
                paths["native_to_mni"] = path
    return paths


def _ants_affine_to_ras(path):
    try:
        data = loadmat(path)
        (parameters,) = (value.ravel() for key, value in data.items()
                         if re.fullmatch(r"AffineTransform_(?:float|double)_3_3", key))
        centre = data["fixed"].ravel()
        if parameters.size != 12 or centre.size != 3:
            raise ValueError("affine dimensions")
        linear = parameters[:9].reshape(3, 3).astype(float)
        fixed_to_moving = np.eye(4)
        fixed_to_moving[:3, :3] = linear
        fixed_to_moving[:3, 3] = parameters[9:] + centre - linear @ centre
        flip = np.diag([-1., -1., 1., 1.])
        return affine_ok(flip @ np.linalg.inv(affine_ok(fixed_to_moving)) @ flip)
    except (TypeError, ValueError, KeyError, np.linalg.LinAlgError) as exc:
        raise ValueError(f"无法读取 M2FTrans 的 ANTs 仿射变换：{Path(path).name}") from exc


def _warp_with_saved_affine(source, target, reference, affine, package, key):
    ras = _ants_affine_to_ras(affine)
    _warp_volume(source, reference, ras, target, mask=False)
    transforms = package / "transforms"
    transforms.mkdir(exist_ok=True)
    shutil.copyfile(affine, transforms / f"{key}_ants_lps.mat")
    np.savetxt(transforms / f"{key}_scanner_ras.txt", ras, fmt="%.12g")
    return ras


def _write_tumor_regions(labels_path, reference):
    image = load_reference_volume(labels_path)
    if not same_grid(image, reference):
        raise ValueError("M2FTrans 肿瘤标签与原始参考影像不在同一网格。")
    labels = np.asanyarray(image.dataobj)
    if not np.isin(labels, (0, 1, 2, 4)).all():
        raise ValueError("M2FTrans 肿瘤标签须为 0、1、2 或 4。")
    for name, values in TUMOR_REGIONS.items():
        mask = nib.Nifti1Image(np.isin(labels, values).astype(np.uint8), reference.affine)
        mask.header.set_xyzt_units("mm")
        nib.save(mask, labels_path.with_name(f"{name}.nii.gz"))
    return bool(np.any(labels))


def _save_envelope(brain, path):
    mesh = envelope_surface(brain)
    path.parent.mkdir(exist_ok=True, parents=True)
    mesh.save(path)
    return mesh.n_cells


class PipelineService:
    def __init__(self, root, *, weights=None, threads=8, runner=None, mni_template=None, providers=None, models=None,
                 model_opener=None):
        self.root = Path(root).resolve()
        self.weights = Path(weights).resolve() if weights is not None else self.root.parent / "models" / "hd-bet"
        self._explicit_weights = weights is not None
        self.threads = max(1, min(int(threads), 32))
        self._explicit_mni_template = Path(mni_template).expanduser().resolve() if mni_template else None
        self.runner = runner if runner is not None else DockerRunner()
        self._provider_overrides = providers
        self._models = models
        self._runtime_config_path = config_path(self.root)
        self._runtime_config_lock = Lock()
        self._model_lock = Lock()
        self._model_download_states = {}
        self._model_download_thread = None
        self._model_cancel_event = None
        self._model_active_id = None
        self._model_local_imports = set()
        self._model_opener = model_opener
        self._condition = Condition()
        self._closing = Event()
        self._cancelled = Event()
        self._store = JobStore(self.root / ".pipeline")
        try:
            self._recover()
            self._worker = Thread(target=self._work, daemon=True, name="ecoloc-import-pipeline")
            self._worker.start()
        except BaseException:
            self._store.close()
            raise

    def _recover(self):
        jobs = self._store.list_jobs()
        interrupted = [job for job in jobs if job["state"] in {"running", "cancelling"}]
        cleanup = getattr(self.runner, "cleanup_stale_artifacts", None)
        if cleanup is not None:
            with suppress(Exception):
                cleanup(tuple(job["id"] for job in interrupted))
        _remove_abandoned_directories(self.root / ".pipeline")

        for job in interrupted:
            config = json.loads(job["config"])
            output = Path(config["output_dir"]) if config.get("output_dir") else self.root
            _remove_abandoned_directories(output, prefix=f".ecoloc-publish-{job['id']}-")
            manifest = self._result_manifest(job["id"], config)
            two_stage = config.get("workflow") == TWO_STAGE_WORKFLOW
            if two_stage and config.get("stage2_resumed"):
                result = manifest.parents[1]
                backup = self._stage1_backup(job["id"], result)
                if backup.is_dir() and not os.path.lexists(result):
                    backup.rename(result)
            published = manifest.is_file() and job["stage"] == "publish"
            if published and config.get("archive_name"):
                try:
                    provenance = json.loads((manifest.parent / "qc/provenance.json").read_text(encoding="utf-8"))
                    published = provenance.get("job_id") == job["id"]
                except (OSError, ValueError, AttributeError):
                    published = False
            if published:
                self._record_publication(job["id"], config, manifest, "已恢复此前完成发布的病例。")
                if two_stage and config.get("stage2_resumed"):
                    shutil.rmtree(backup, ignore_errors=True)
            elif (two_stage and config.get("pause_after_stage1") and not config.get("stage2_resumed")
                  and self._owns_stage1(job["id"], manifest.parent)):
                self._mark_awaiting_qc(job["id"], config, manifest.parents[1])
            elif job["state"] == "cancelling":
                self._store.update(job["id"], state="cancelled", log="上次服务退出时任务已进入取消状态。")
            else:
                self._store.update(job["id"], state="failed", error="上次服务退出中断了当前阶段。可重新提交此前配置。")
        for job in jobs:
            if job["state"] == "succeeded" and job["result_manifest"]:
                config = _job_config(job)
                if config.get("workflow") == TWO_STAGE_WORKFLOW and config.get("stage2_resumed"):
                    manifest = self._result_manifest(job["id"], config)
                    backup = self._stage1_backup(job["id"], manifest.parents[1])
                    with suppress(OSError):
                        if manifest.is_file() and backup.resolve() == backup:
                            shutil.rmtree(backup)

    def _containers(self):
        try:
            return self.runner.containers(), ""
        except (ValueError, OSError) as exc:
            return [], str(exc)

    def _brain_reason(self, registry=None):
        if find_spec("HD_BET") is None:
            return "当前 Python 环境缺少 HD-BET。请通过 Pixi skullstrip 环境启动导入服务。"
        try:
            self._brain_weights(registry)
        except ValueError as exc:
            return str(exc)
        return ""

    def _brain_weights(self, registry=None):
        if not self._explicit_weights:
            if registry is None:
                registry = self._resolver().registry
            model = MODELS["mic-dkfz-hd-bet"]
            path = registry.root.joinpath(*model.directory.parts)
            if path.is_dir():
                try:
                    registry.verify(model.id, cached=True)
                    return path
                except (OSError, ValueError) as exc:
                    try:
                        check_hd_bet_weights(self.weights)
                    except ValueError:
                        raise ValueError(str(exc)) from exc
                    return self.weights
        check_hd_bet_weights(self.weights)
        return self.weights

    def _runtime_config(self):
        return RuntimeConfig(self._runtime_config_path, models=self._models)

    @property
    def mni_template(self):
        if self._explicit_mni_template is not None:
            return self._explicit_mni_template
        value = self._runtime_config().value("mni_template")
        return Path(value).expanduser().resolve() if value else None

    def get_runtime_config(self) -> dict:
        """Report saved overrides and the effective paths for this workspace."""
        return self._runtime_config().report()

    def update_runtime_config(self, payload: dict) -> dict:
        """Save a validated partial update and return the refreshed capabilities."""
        with self._runtime_config_lock:
            update_saved(self._runtime_config_path, payload)
        report = self.capabilities()
        return {"runtime": report["runtime"], "capabilities": report}

    def list_models(self, *, refresh: bool = False) -> dict:
        """Report verified models and a snapshot of the current download batch."""
        registry = ModelRegistry(self._runtime_config().models_dir)
        with self._model_lock:
            cancel = self._model_cancel_event
            active_id = self._model_active_id
            cancel_requested = cancel is not None and cancel.is_set()
            snapshots = {model_id: (state, state.copy()) for model_id in MODELS
                         if (state := self._model_download_states.get((registry.root, model_id))) is not None}
        # Any successful downloads in the snapshot were installed before this disk check.
        models = registry.status(cached=not refresh)
        for model in models:
            original, state = snapshots.get(model["id"], (None, None))
            if state and model["ready"] and state["state"] in {"failed", "manual_required"}:
                key = (registry.root, model["id"])
                with self._model_lock:
                    if self._model_download_states.get(key) is original:
                        del self._model_download_states[key]
                state = None
            model["download"] = state if state is not None else _model_download_state()
        return {"models_dir": str(registry.root), "busy": cancel is not None, "active_model_id": active_id,
                "cancel_requested": cancel_requested,
                "summary": {"core_total": sum(model["core"] for model in models),
                            "core_ready": sum(model["core"] and model["ready"] for model in models),
                            "total": len(models), "ready": sum(model["ready"] for model in models)},
                "models": models}

    def start_model_download(self, model_ids=None, *, include_optional: bool = False) -> dict:
        """Queue a sequential download batch for explicit models or all missing models."""
        all_missing = model_ids is None or model_ids == "all_missing"
        if all_missing:
            model_ids = [model.id for model in MODELS.values() if model.core or include_optional]
        elif not isinstance(model_ids, list):
            raise ValueError("请选择模型 ID 列表，或使用 all_missing。")
        for model_id in model_ids:
            if not isinstance(model_id, str) or model_id not in MODELS:
                raise ValueError(f"未知模型：{model_id}")
        model_ids = list(dict.fromkeys(model_ids))

        registry = ModelRegistry(self._runtime_config().models_dir)
        with self._model_lock:
            if self._closing.is_set():
                raise ValueError("服务正在关闭，无法下载模型。")
            if self._model_cancel_event is not None:
                raise ValueError("已有模型下载任务正在运行。")
            if any((registry.root, model_id) in self._model_local_imports for model_id in model_ids):
                raise ValueError("所选模型正在本地导入，请等待导入完成后再下载。")
            queued = []
            for entry in registry.status(model_ids, cached=True):
                model_id = entry["id"]
                if entry["ready"]:
                    if all_missing:
                        continue
                    state = _model_download_state("succeeded", percent=100.0)
                elif entry["auto_downloadable"]:
                    state = _model_download_state("queued", file_count=len(entry["download_urls"]))
                    queued.append(model_id)
                else:
                    files = "、".join(entry["required_files"])
                    hint = f"请从官方链接 {entry['manual_url']} 下载 {files}，然后使用「本地导入」完成校验安装。"
                    state = _model_download_state("manual_required", manual_hint=hint,
                                                  error=entry["manual_note"] or "此模型需要手动下载。")
                self._model_download_states[registry.root, model_id] = state
            if queued:
                cancel = Event()
                thread = Thread(target=self._download_models, args=(registry, queued, cancel),
                                daemon=True, name="ecoloc-model-download")
                self._model_cancel_event = cancel
                try:
                    thread.start()
                except RuntimeError as exc:
                    self._model_cancel_event = None
                    for model_id in queued:
                        self._model_download_states[registry.root, model_id].update(
                            state="failed", error=f"无法启动模型下载：{exc}", manual_hint=MODEL_MANUAL_FALLBACK)
                    raise
                self._model_download_thread = thread
        return self.list_models()

    def _download_models(self, registry, model_ids, cancel):
        def report(progress):
            fields = progress.copy()
            phase = fields.pop("phase")
            with self._model_lock:
                self._model_download_states[registry.root, model_id].update(fields, state=phase)

        try:
            for index, model_id in enumerate(model_ids):
                with self._model_lock:
                    self._model_active_id = model_id
                    state = self._model_download_states[registry.root, model_id]
                    state.update(state="downloading")
                try:
                    registry.download_model(model_id, progress_callback=report, cancel_event=cancel,
                                            opener=self._model_opener)
                except ModelDownloadCancelled:
                    with self._model_lock:
                        for pending in model_ids[index:]:
                            self._model_download_states[registry.root, pending].update(state="cancelled")
                    break
                except Exception as exc:
                    with self._model_lock:
                        state.update(state="failed", error=str(exc) or type(exc).__name__,
                                     manual_hint=MODEL_MANUAL_FALLBACK)
                else:
                    with self._model_lock:
                        state.update(state="succeeded", percent=100.0)
        finally:
            with self._model_lock:
                self._model_active_id = None
                self._model_cancel_event = None

    def cancel_model_download(self) -> dict:
        """Request cancellation and return the latest available model states."""
        with self._model_lock:
            if self._model_cancel_event is not None:
                self._model_cancel_event.set()
        return self.list_models()

    def import_local_model(self, model_id: str, source_path: str) -> dict:
        """Verify and install a local file, directory or registered archive."""
        if not isinstance(model_id, str) or model_id not in MODELS:
            raise ValueError(f"未知模型：{model_id}")
        if not isinstance(source_path, str):
            raise ValueError("请输入本地模型文件或目录路径。")
        source_path = source_path.strip()
        if len(source_path) >= 2 and source_path[0] in {'"', "'"} and source_path[-1] == source_path[0]:
            source_path = source_path[1:-1]
        if not source_path.strip():
            raise ValueError("请输入本地模型文件或目录路径。")

        registry = ModelRegistry(self._runtime_config().models_dir)
        key = (registry.root, model_id)
        with self._model_lock:
            state = self._model_download_states.get(key, {})
            if key in self._model_local_imports or state.get("state") in {"queued", "downloading", "verifying"}:
                raise ValueError("此模型已有下载或导入任务，请等待任务结束后再导入。")
            self._model_local_imports.add(key)
        try:
            source = local_path(Path(source_path).expanduser().absolute())
            registry.import_model(model_id, source)
        except FileNotFoundError as exc:
            raise ValueError(f"本地模型路径不存在或缺少必需文件：{exc}") from exc
        except (OSError, ValueError, RuntimeError, BadZipFile, KeyError) as exc:
            raise ValueError(f"本地模型导入失败，请核对路径、必需文件及其 SHA-256：{exc}") from exc
        else:
            with self._model_lock:
                self._model_download_states[key] = _model_download_state("succeeded", percent=100.0)
        finally:
            with self._model_lock:
                self._model_local_imports.remove(key)
        return {"models": self.list_models(refresh=True), "capabilities": self.capabilities()}

    def capabilities(self):
        clear = getattr(self.runner, "clear_probe_cache", None)
        if clear is not None:
            clear()
        report = self._capabilities()
        report["containers"] = [{key: value for key, value in item.items() if key != "mounts"}
                                for item in report["containers"]]
        external_labels = {"eclare": "ECLARE 厚扫重建", "recon_all_clinical": "FreeSurfer recon-all-clinical"}
        report["external_stages"] = [
            {"id": step["id"], "label": external_labels[step["id"]], "automated": step["available"],
             "note": step["reason"] or "两阶段预处理可自动运行此步骤。"}
            for step in report["steps"] if step["id"] in external_labels
        ]
        return report

    def _resolver(self, runtime=None):
        return ProviderResolver(self.runner, overrides=self._provider_overrides,
                                runtime=runtime if runtime is not None else self._runtime_config())

    def _capabilities(self):
        containers, docker_error = self._containers()
        runtime = self._runtime_config()
        resolver = self._resolver(runtime)
        selections = {key: resolver.resolve(key, containers, docker_error) for key in CAPABILITIES}
        vascular, vascular_error = selections["vascular"]
        reasons = {key: "" if choice else error for key, (choice, error) in selections.items()}
        reasons.update(brain_extract=self._brain_reason(resolver.registry), envelope="", publish="")
        template_available = runtime.effective["mni_template"]["exists"]
        if self._explicit_mni_template is not None:
            template_available = path_exists("mni_template", self._explicit_mni_template)
        reasons["mni"] = reasons["register"] or ("" if template_available else MNI_TEMPLATE_REQUIRED)
        available = [{"id": key, "label": label, "available": not reasons[key], "reason": reasons[key]}
                     for key, label in STAGES.items()]
        methods = [{"id": method, "label": item.get("label", method), "available": item["available"],
                    "reason": item.get("reason", ""), "provider": provider_info(item)}
                   for method, item in vascular.items()]
        public = {key: {"available": bool(choice), "reason": error,
                        "provider": provider_info(choice)}
                  for key, (choice, error) in selections.items() if key != "vascular"}
        public["vascular"] = {"available": bool(vascular), "reason": vascular_error, "methods": methods}
        return {"steps": available, "containers": containers, "vascular_methods": methods, "providers": public,
                "runtime": runtime.report()}

    def _inventory_provider(self, containers, docker_error=""):
        provider, reason = self._resolver().resolve("dicom_inventory", containers, docker_error)
        if not provider and reason.startswith("ECOLOC_PROVIDER_"):
            raise ValueError(reason)
        if (provider and provider["kind"] == "legacy-container"
                and not ((self._provider_overrides or {}).get("dicom_inventory") or os.getenv("ECOLOC_PROVIDER_DICOM_INVENTORY"))):
            # Among eligible legacy containers, prefer one already mounting this source.
            return None
        return provider

    def inventory(self, path):
        containers, error = self._containers()
        return input_inventory(local_path(path), self.runner, containers,
                               resolve_provider=lambda: self._inventory_provider(containers, error))

    def batch_inventory(self, root_path):
        root = local_path(root_path)
        if not root.is_dir():
            raise ValueError("请选择包含病例或 NIfTI 文件的本机目录。")
        entries = [path for path in sorted(root.iterdir(), key=lambda path: (path.name.casefold(), path.name))
                   if not path.name.startswith(".") and not path.is_symlink() and not path.is_junction()]
        warnings = []
        containers, error = self._containers()
        patients = []
        for path in entries:
            if not path.is_dir() or path.name.lower() in PATIENT_OUTPUT_DIRECTORIES:
                continue
            inventory = patient_input_inventory(path, self.runner, containers,
                                                resolve_provider=lambda: self._inventory_provider(containers, error))
            if not inventory["items"] and not inventory["has_dicom"]:
                continue
            if len(patients) == BATCH_LIMIT:
                warnings.append(f"批次盘点仅显示前 {BATCH_LIMIT} 个候选病例。")
                break
            patients.append(_patient_summary(path, inventory))
        if patients:
            return {"root_path": str(root), "mode": "subdirectories", "patients": patients, "warnings": warnings}

        skipped = 0
        for path in entries:
            if not path.is_file() or not path.name.lower().endswith((".nii", ".nii.gz")):
                continue
            item = volume_item(path)
            if not _usable_input(item):
                skipped += 1
                continue
            if len(patients) == BATCH_LIMIT:
                warnings.append(f"批次盘点仅显示前 {BATCH_LIMIT} 个候选病例。")
                break
            item["modality"] = "t1ce"
            patients.append(_patient_summary(path, {"items": [item], "warnings": []}, flat=True))
        if skipped:
            warnings.append(f"跳过 {skipped} 个无法用作三维输入的 NIfTI 文件。")
        if not patients:
            warnings.append("没有发现候选病例或可读取的三维 NIfTI 文件。")
        return {"root_path": str(root), "mode": "flat_files" if patients else "empty",
                "patients": patients, "warnings": warnings}

    def wildcard_inventory(self, payload: dict) -> dict:
        if not isinstance(payload, dict):
            raise ValueError("通配符盘点配置须为 JSON 对象。")
        root = local_path(payload.get("path") or payload.get("root_path"))
        if not root.is_dir():
            raise ValueError("请选择用于通配符盘点的本机目录。")
        mode = payload.get("mode", "batch")
        if mode not in ("batch", "single"):
            raise ValueError("盘点模式须为 batch 或 single。")

        requested_patterns = payload.get("patterns")
        if requested_patterns is None:
            requested_patterns = DEFAULT_WILDCARD_PATTERNS
        if not isinstance(requested_patterns, dict):
            raise ValueError("通配符模式须为按模态指定的 JSON 对象。")
        for modality, pattern in requested_patterns.items():
            if modality not in MODALITIES:
                raise ValueError(f"未知的影像模态：{modality}。")
            if not isinstance(pattern, str):
                raise ValueError(f"{modality} 的通配符模式须为字符串。")
        patterns = {modality: requested_patterns.get(modality, "") for modality in MODALITY_ORDER}
        tokens_by_modality = {modality: [token for part in re.split(r"[,;]", pattern) if (token := part.strip().lower())]
                              for modality, pattern in patterns.items()}
        if not any(tokens_by_modality.values()):
            raise ValueError("请至少为一种影像模态填写非空的通配符模式。")

        warnings = []
        folders = [root]
        if mode == "batch":
            folders = sorted((path for path in root.iterdir() if not path.name.startswith(".")
                              and path.name.lower() not in PATIENT_OUTPUT_DIRECTORIES and not path.is_symlink()
                              and not path.is_junction() and path.is_dir()),
                             key=lambda path: (path.name.casefold(), path.name))
            if len(folders) > BATCH_LIMIT:
                warnings.append(f"批次盘点仅显示前 {BATCH_LIMIT} 个候选病例。")
        patients = [_wildcard_patient_summary(path, tokens_by_modality) for path in folders[:BATCH_LIMIT]]
        by_modality = {}
        for modality, pattern in patterns.items():
            matches = [patient["matches"][modality] for patient in patients]
            by_modality[modality] = {
                "pattern": pattern, "active": bool(tokens_by_modality[modality]),
                "matched_patients": sum(any(item["valid"] for item in items) for items in matches),
                "missing_patients": sum(modality in patient["missing_modalities"] for patient in patients),
                "ambiguous_patients": sum(len(items) > 1 for items in matches),
                "matched_files": sum(map(len, matches)),
            }
        summary = {"patient_count": len(patients), "matched_file_count": sum(p["matched_file_count"] for p in patients),
                   "by_modality": by_modality}
        for status in ("complete", "missing", "ambiguous", "empty"):
            summary[f"{status}_patients"] = sum(patient["status"] == status for patient in patients)
        return {"root_path": str(root), "mode": mode, "patients": patients, "warnings": warnings, "summary": summary}

    def register_case(self, manifest_path):
        path = local_path(manifest_path)
        if path.name.lower() != "case.json" or not path.is_file():
            raise ValueError("请选择本机病例目录中的 case.json。")
        if path.is_relative_to(self.root / ".pipeline"):
            raise ValueError("暂存任务目录中的病例清单不可登记。")
        try:
            case = load_manifest(path)
        except (OSError, KeyError, TypeError, RuntimeError, ImageFileError) as exc:
            raise ValueError(f"病例清单或相关资产无效：{exc}") from exc
        return self._store.register(self._external_case_id(path), case.label, path)

    def generate_case_ventricles(self, manifest_path: str | Path) -> dict:
        """Backfill a saved case's ventricular display assets in native and MNI space."""
        manifest = Path(manifest_path).resolve()
        if manifest.name.lower() != "case.json" or not manifest.is_file():
            raise ValueError("请选择本机病例目录中的 case.json。")
        root = manifest.parent
        with _case_manifest_lock:
            try:
                case = load_manifest(manifest)
            except (OSError, KeyError, TypeError, RuntimeError, ImageFileError) as exc:
                raise ValueError(f"病例清单或相关资产无效：{exc}") from exc
            cached = case_asset_path(root, ENVELOPE_ASEG_LABELS)
            lesion = tumor_mask(case)
            result = None
            if cached.is_file():
                with suppress(OSError, EOFError, ImageFileError, ValueError, ZlibError):
                    result = extract_ventricles_from_aseg(
                        load_reference_volume(cached), case.reference_image,
                        tumor_mask=lesion.mask if lesion is not None else None,
                    )
            if result is not None:
                return self._publish_case_ventricles(case, result, used_cached_aseg=True)
            data = json.loads(manifest.read_text(encoding="utf-8"))
            source = case_asset_path(root, data["reference"])
            reference_hash = case.reference["files"]["reference_volume"]["sha256"]

        containers, error = self._containers()
        provider, reason = self._resolver().resolve("recon_all_clinical", containers, error)
        if not provider:
            raise ValueError(f"生成脑室需要 FreeSurfer Docker 镜像或 .simg/.sif 镜像及有效的 license.txt。{reason}")
        scratch = self.root / ".pipeline"
        if not self._is_unified(provider):
            scratch = self.runner.scratch_root(provider)
            if scratch is None:
                raise ValueError("FreeSurfer 容器缺少可用的共享处理目录。")
        with TemporaryDirectory(prefix=".ecoloc-synthseg-", dir=scratch) as temporary:
            aseg = self._synthseg_aseg(provider, source, Path(temporary))
            with _case_manifest_lock:
                case = load_manifest(manifest)
                if case.reference["files"]["reference_volume"]["sha256"] != reference_hash:
                    raise ValueError("生成脑室期间参考影像已更改，请重试。")
                lesion = tumor_mask(case)
                result = extract_ventricles_from_aseg(
                    aseg, case.reference_image, tumor_mask=lesion.mask if lesion is not None else None,
                )
                return self._publish_case_ventricles(case, result, used_cached_aseg=False)

    def _synthseg_aseg(self, provider, source, scratch):
        inputs, output = scratch / "input", scratch / "output"
        inputs.mkdir()
        output.mkdir()
        reference_path, aseg_path = inputs / "ref.nii.gz", output / "aseg.nii.gz"
        _write_volume(source, reference_path, dtype=np.float32)
        if self._is_unified(provider):
            self._run_isolated(None, provider, inputs, output, [
                "mri_synthseg", "--i", "/input/ref.nii.gz", "--o", "/output/aseg.nii.gz",
                "--threads", str(self.threads), "--robust",
            ])
        else:
            command = self.runner.synthseg_command(provider, scratch, reference_path, aseg_path, self.threads)
            self._run(None, command, docker=True)
        if not aseg_path.is_file():
            raise ValueError("FreeSurfer mri_synthseg 未生成 ASEG 分割。")
        return load_reference_volume(aseg_path)

    @staticmethod
    def _publish_case_ventricles(case, result, *, used_cached_aseg):
        """Publish a complete backfill while the caller holds the case manifest lock."""
        aligned, mask, mesh = result
        if mask is None:
            raise ValueError("未能从 ASEG 分割中提取到脑室区域。")
        manifest = case.manifest_path
        root = manifest.parent
        voxels = int(np.count_nonzero(mask.mask))
        triangles = int(mesh.n_faces)
        volume_ml = voxels * abs(float(np.linalg.det(mask.affine[:3, :3]))) / 1000
        metadata = {"voxels": voxels, "volume_ml": volume_ml, "triangles": triangles,
                    "tumor_excluded": tumor_mask(case) is not None,
                    "used_cached_aseg": used_cached_aseg}
        with TemporaryDirectory(prefix=".ventricles-", dir=root) as temporary:
            staging = Path(temporary)
            labels_path = staging / ENVELOPE_ASEG_LABELS
            labels_path.parent.mkdir()
            nib.save(aligned, labels_path)
            fields = write_ventricle_assets(staging, mask, mesh)
            files = [ENVELOPE_ASEG_LABELS, NATIVE_VENTRICLES_MASK, NATIVE_VENTRICLES_SURFACE]
            assets = case.assets
            if (root / MNI).is_dir() and assets is not None and MNI in assets.spaces and assets.native_to_mni is not None:
                mni_reference = load_reference_volume(assets.spaces[MNI].reference)
                ras = affine_ok(np.loadtxt(assets.native_to_mni))
                mni_mask = f"{MNI}/ventricles_mask.nii.gz"
                mni_surface = f"{MNI}/surfaces/ventricles.vtp"
                (staging / mni_surface).parent.mkdir(parents=True)
                _warp_volume(staging / NATIVE_VENTRICLES_MASK, mni_reference, ras, staging / mni_mask, mask=True)
                mesh.transform(ras, inplace=False).save(staging / mni_surface)
                files.extend((mni_mask, mni_surface))
            provenance = "qc/provenance.json"
            provenance_path = case_asset_path(root, provenance)
            if provenance_path.is_file():
                data = json.loads(provenance_path.read_text(encoding="utf-8-sig"))
                (staging / "qc").mkdir()
                write_json(staging / provenance, {**data, "ventricles": metadata})
                files.append(provenance)
            data = json.loads(manifest.read_text(encoding="utf-8"))
            write_json(staging / manifest.name, {**data, **fields})
            files.append(manifest.name)

            previous = staging / "previous"
            previous.mkdir()
            published = []
            try:
                for index, relative in enumerate(files):
                    target = case_asset_path(root, relative)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    backup = previous / str(index) if target.is_file() else None
                    if backup is not None:
                        shutil.copyfile(target, backup)
                    os.replace(staging / relative, target)
                    published.append((target, backup))
                load_manifest(manifest)
            except BaseException:
                for target, backup in reversed(published):
                    if backup is None:
                        target.unlink()
                    else:
                        os.replace(backup, target)
                raise
        return {"ok": True, "voxels": voxels, "volume_ml": volume_ml, "triangles": triangles,
                "manifest_path": str(manifest), "used_cached_aseg": used_cached_aseg}

    @staticmethod
    def _external_case_id(path):
        key = hashlib.sha256(os.path.normcase(str(path)).encode()).hexdigest()[:24]
        return f"external-{key}"

    def _result_manifest(self, job_id, config):
        base = Path(config["output_dir"]) if config.get("output_dir") else self.root
        archive_name = config.get("archive_name")
        if archive_name:
            return base / archive_name / "ecoloc/case.json"
        return base / job_id / "case.json"

    def _record_publication(self, job_id, config, manifest, log):
        registration = None
        if config.get("archive_name") or config.get("output_dir"):
            registration = self._external_case_id(manifest), config["label"] or "预处理病例", manifest
        self._store.update(job_id, state="succeeded", result_manifest=str(manifest), log=log, registration=registration)

    def list_cases(self):
        return self._store.list_cases()

    def unregister_case(self, case_id: str) -> dict:
        if not isinstance(case_id, str) or not case_id.strip():
            raise ValueError("请指定有效的登记病例 ID。")
        case_id = case_id.strip()
        with self._condition:
            if not self._store.unregister(case_id):
                raise ValueError("找不到指定的登记病例记录。")
        return {"unregistered": True, "case_id": case_id}

    def _preflight(self, config, *, report=None):
        if not isinstance(config, dict):
            raise ValueError("任务配置须为 JSON 对象。")
        workflow = config.get("workflow")
        if workflow == TWO_STAGE_WORKFLOW:
            return self._preflight_two_stage(config, report=report)
        if workflow not in (None, T1CE_WORKFLOW, MULTI_SEQUENCE_WORKFLOW):
            raise ValueError("未知的影像预处理流程。")
        output_dir = _normalize_output_dir(config.get("output_dir"), self.root)
        input_path = config.get("input_path")
        if workflow == T1CE_WORKFLOW and isinstance(input_path, str):
            input_path = input_path.strip()
            if input_path.startswith('"') and input_path.endswith('"'):
                input_path = input_path[1:-1]
        source = local_path(input_path)
        if workflow == T1CE_WORKFLOW:
            if not source.is_file() or not source.name.lower().endswith((".nii", ".nii.gz")):
                raise ValueError("请选择一份实采 T1ce NIfTI（.nii 或 .nii.gz）。")
            if any(not isinstance(config.get(key, False), bool) for key in ("mni", "vascular")):
                raise ValueError("MNI 与血管处理选项须为布尔值。")
            guided_steps = ["supersynth", "tumor_m2ftrans"]
            guided_steps.extend(key for key in ("mni", "vascular") if config.get(key))
            config = {
                "input_path": str(source), "label": config.get("label", ""),
                "modalities": {"t1ce": {"path": str(source), "source_kind": "acquired"}},
                "reference": "t1ce", "steps": guided_steps, "vascular_method": config.get("vascular_method"),
                "vascular_methods": config.get("vascular_methods"),
            }
        scope = source if source.is_dir() else source.parent
        selection = config.get("modalities")
        reference = config.get("reference")
        steps = config.get("steps", [])
        if not isinstance(selection, dict) or not set(selection) <= MODALITIES | MASK_MODALITIES:
            raise ValueError("影像选择须用 t1、t1ce、t2、flair 或已有掩膜、血管体积。")
        if not isinstance(reference, str) or reference not in MODALITIES or reference not in selection:
            raise ValueError("请选择一个已提供的参考模态。")
        if not isinstance(steps, list) or any(not isinstance(step, str) or step not in STAGES
                                              or step in {"eclare", "recon_all_clinical"} for step in steps):
            raise ValueError("任务包含未知处理步骤。")
        if "supersynth" in steps and workflow != T1CE_WORKFLOW:
            raise ValueError("请使用 T1ce 单序列入口运行 SuperSynth。")
        steps = set(steps) | {"envelope", "publish"}
        results = config.get("m2ftrans_results")
        moving = (set(selection) & MODALITIES) - {reference}
        m2f_affines = {}
        if results:
            results = local_path(results)
            if not results.is_dir() or {"brain_mask", "tumor_mask"} & selection.keys():
                raise ValueError("请选择 M2FTrans 结果目录，由该目录提供脑掩膜与肿瘤标签。")
            m2f_qc, m2f_files = _m2ftrans_files(results, reference)
            m2f_affines = _m2ftrans_affines(results, reference, moving)
            steps -= {"brain_extract", "tumor_m2ftrans"}
        infer_tumor = "tumor_m2ftrans" in steps
        if infer_tumor:
            steps -= {"brain_extract", "register"}
        have_native_affines = bool(results) and moving <= m2f_affines.keys()
        if "native_to_mni" in m2f_affines and not path_exists("mni_template", self.mni_template):
            m2f_affines.pop("native_to_mni", None)
        have_mni_affine = "native_to_mni" in m2f_affines
        reusable = {stage for stage, available in (("register", have_native_affines), ("mni", have_mni_affine))
                    if available}
        report = self._capabilities() if report is None else report
        for step in report["steps"]:
            if step["id"] in steps - reusable and not step["available"]:
                raise ValueError(f"{step['label']}不可用。{step['reason']}")
        if infer_tumor and {"brain_mask", "tumor_mask"} & selection.keys():
            raise ValueError("M2FTrans 会生成脑掩膜和肿瘤掩膜，请取消单独选择的脑或肿瘤掩膜。")
        container_name = config.get("container")
        if container_name is not None and not isinstance(container_name, str):
            raise ValueError("容器须从现有容器列表选择。")
        ready = [item for item in report["containers"] if item["running"]]
        selected = next((item for item in ready if container_name in (item["name"], item["id"])), None)
        if container_name and selected is None:
            raise ValueError("选定 Docker 容器当前未运行或已不存在。")
        if selected:
            for capability in (steps - reusable) & (LEGACY_FLAGS.keys() | {"mni"}):
                self._select_provider(capability, ready, selected=selected)
        items = {}
        resolved = {}
        for key, raw in selection.items():
            kind = raw.get("source_kind") if isinstance(raw, dict) else None
            value = (raw.get("id") or raw.get("path")) if isinstance(raw, dict) else raw
            if not isinstance(value, str) or (kind is not None and (not isinstance(kind, str) or kind not in SOURCE_KINDS)):
                raise ValueError(f"{key} 需要有效的盘点路径或序列 ID。")
            if value.startswith(("dicom:", "volume-")) and not items:
                inventory = input_inventory(source, self.runner, ready,
                                            resolve_provider=lambda: self._inventory_provider(ready))
                items = {item["id"]: item for item in inventory["items"]}
            if DICOM_ID.fullmatch(value):
                item = items.get(value)
                if key not in MODALITIES or "dicom_convert" not in steps or not item or not item.get("convertible"):
                    raise ValueError(f"{key} 需要已盘点且可转换的 DICOM MR 序列，以及 DICOM 转换步骤。")
            else:
                path = local_path(items.get(value, {}).get("path", value))
                if not path.is_file() or not path.is_relative_to(scope) or not match_volume_suffix(path.name):
                    raise ValueError(f"{key} 须为输入目录内的 NIfTI、MGZ 或 MGH 文件。")
                item = volume_item(path)
                if item["shape"] is None or len(item["shape"]) != 3:
                    raise ValueError(f"{key} 须为可读取的三维体积。")
            if kind == "acquired" and item["source_kind"] in {"synthetic", "derived"}:
                raise ValueError(f"{key} 的盘点资料表明它是合成或衍生影像。")
            resolved[key] = {"path": item["path"], "source_kind": kind or item["source_kind"],
                             "series_id": item["id"] if item["format"] == "dicom" else None}
        if results:
            if resolved[reference]["series_id"]:
                raise ValueError("请使用 M2FTrans 分割时的原始参考 NIfTI。")
            hashes = m2f_qc.get("input_sha256", {})
            for key, item in resolved.items():
                if key in hashes and (item["series_id"] or file_hash(Path(item["path"])) != hashes[key]):
                    raise ValueError(f"{key} 与 M2FTrans 分割时的原始输入不一致。")
            for key, path in m2f_files.items():
                resolved[key] = {"path": str(path), "source_kind": "derived", "series_id": None}
        if len({(item["path"], item["series_id"]) for item in resolved.values()}) != len(resolved):
            raise ValueError("不同模态与掩膜需要各自明确的输入文件或序列。")
        if resolved[reference]["series_id"] is None:
            reference_image = load_reference_volume(resolved[reference]["path"])
            for key, item in resolved.items():
                if key == reference or item["series_id"] or (key in MODALITIES and ("register" in steps or infer_tumor)):
                    continue
                if not same_grid(load_reference_volume(item["path"]), reference_image):
                    raise ValueError(f"{key} 与参考影像网格不同，需要先选择配准或提供已配准输入。")
        if "dicom_convert" in steps and not any(item["series_id"] for item in resolved.values()):
            raise ValueError("DICOM 转换需要至少一份已选择的 DICOM 序列。")
        if "brain_extract" in steps:
            if "brain_mask" in resolved or resolved.get("t1", {}).get("source_kind") != "acquired":
                raise ValueError("HD-BET 需已确认为实采的 T1。使用已有脑掩膜时请选择该掩膜并关闭脑提取。")
        elif "brain_mask" not in resolved and not infer_tumor:
            raise ValueError("请选择肿瘤分割、HD-BET 脑提取或已有脑掩膜。")

        methods = []
        if "vascular" in steps:
            methods = _vascular_selection(config, report["vascular_methods"])
            if resolved.get("t1ce", {}).get("source_kind") != "acquired":
                raise ValueError("血管提取需要已确认为实采的 T1ce。")
            if {"vascular_mask", "vascular_volume"} & resolved.keys():
                raise ValueError("请选择已有血管结果或执行新的血管提取。")
        label = config.get("label", "")
        if not isinstance(label, str):
            raise ValueError("病例名称须为文字。")
        return {"input_path": str(source), "modalities": resolved, "reference": reference,
                "workflow": workflow, "output_dir": str(output_dir) if output_dir is not None else None,
                "m2ftrans_results": str(results) if results else None,
                "m2ftrans_affines": {key: str(path) for key, path in m2f_affines.items()},
                "requested_container": container_name,
                "steps": [step for step in STAGES if step in steps],
                "vascular_method": methods[0] if methods else None, "vascular_methods": methods,
                "label": sanitize_case_label(label)}

    def _preflight_two_stage(self, config, *, report=None):
        report = self._capabilities() if report is None else report
        available = {step["id"]: step["available"] for step in report["steps"]}
        output_dir = _normalize_output_dir(config.get("output_dir"), self.root)
        source = local_path(config.get("input_path"))
        scope = source if source.is_dir() else source.parent
        selection = config.get("modalities")
        if not isinstance(selection, dict) or not selection.keys() <= MODALITIES | MASK_MODALITIES:
            raise ValueError("影像选择须用 t1、t1ce、t2、flair 或已有掩膜、血管体积。")
        modalities = [key for key in MODALITY_ORDER if key in selection]
        if not modalities:
            raise ValueError("请至少选择一种 MRI 模态。")

        single_t1ce = modalities == ["t1ce"] and available["supersynth"]
        defaults = {"eclare": True, "fill_missing": single_t1ce,
                    "tumor_m2ftrans": True, "vascular": False, "recon_all_clinical": available["recon_all_clinical"],
                    "mni": False, "pause_after_stage1": False, "brain_extract": False}
        options = {key: config.get(key, default) for key, default in defaults.items()}
        options["fill_missing"] = config.get("fill_missing", config.get("supersynth", defaults["fill_missing"]))
        if any(not isinstance(value, bool) for value in options.values()):
            raise ValueError("两阶段处理选项须为布尔值。")
        steps = {"envelope", "publish"}
        steps.update(key for key in ("tumor_m2ftrans", "recon_all_clinical", "mni", "brain_extract") if options[key])

        ready = [item for item in report["containers"] if item["running"]]
        inventory = None
        resolved, spacing, images = {}, {}, {}
        for key, raw in selection.items():
            kind = raw.get("source_kind") if isinstance(raw, dict) else None
            value = (raw.get("id") or raw.get("path")) if isinstance(raw, dict) else raw
            if not isinstance(value, str) or (kind is not None and (not isinstance(kind, str) or kind not in SOURCE_KINDS)):
                raise ValueError(f"{key} 需要有效的盘点路径或序列 ID。")
            if value.startswith(("dicom:", "volume-")) and inventory is None:
                result = input_inventory(source, self.runner, ready,
                                         resolve_provider=lambda: self._inventory_provider(ready))
                inventory = {item["id"]: item for item in result["items"]}
            item = (inventory or {}).get(value)
            if DICOM_ID.fullmatch(value):
                if key not in MODALITIES or not item or not item.get("convertible"):
                    raise ValueError(f"{key} 需要已盘点且可转换的 DICOM MR 序列。")
                steps.add("dicom_convert")
            else:
                path = local_path(item["path"] if item else value)
                if not path.is_file() or not path.is_relative_to(scope) or not match_volume_suffix(path.name):
                    raise ValueError(f"{key} 须为输入目录内的 NIfTI、MGZ 或 MGH 文件。")
                item = volume_item(path)
                images[key] = load_reference_volume(path)
            detected = item["source_kind"]
            if kind == "acquired" and detected in {"synthetic", "derived"}:
                raise ValueError(f"{key} 的盘点资料表明它是合成或衍生影像。")
            resolved[key] = {"path": item["path"], "source_kind": kind or detected,
                             "series_id": item["id"] if item["format"] == "dicom" else None}
            if key in MODALITIES:
                spacing[key] = item["max_spacing_mm"]
        if len({(item["path"], item["series_id"]) for item in resolved.values()}) != len(resolved):
            raise ValueError("不同模态与掩膜需要各自明确的输入文件或序列。")

        thin = [key for key in modalities if spacing[key] is not None and spacing[key] <= 2.]
        thick = [key for key in modalities if spacing[key] is not None and spacing[key] > 2.]
        all_thick = len(thick) == len(modalities)
        reference = config.get("reference")
        if reference is None or reference == "auto":
            reference = (thin or modalities)[0]
            working_grid_mm = 1. if all_thick else None
        else:
            if reference not in modalities:
                raise ValueError("请选择一个已提供的参考模态。")
            working_grid_mm = 1. if reference in thick and (options["eclare"] or all_thick) else None
        eclare_modalities = [key for key in thick if resolved[key]["source_kind"] != "synthetic"] if options["eclare"] else []
        if eclare_modalities:
            steps.add("eclare")

        t1ce_kind = resolved.get("t1ce", {}).get("source_kind")
        supersynth_targets = []
        if t1ce_kind is not None and t1ce_kind != "synthetic" and (options["fill_missing"] or single_t1ce):
            supersynth_targets = [key for key in SYNTH_FILES if key not in resolved]
            if supersynth_targets:
                steps.add("supersynth")
        if len(modalities) + len(supersynth_targets) > 1 or working_grid_mm is not None:
            steps.add("register")
        register_requires_flirt = bool(supersynth_targets) or any(
            working_grid_mm is not None or reference in eclare_modalities or key in eclare_modalities
            or reference not in images or key not in images or not same_grid(images[key], images[reference])
            for key in modalities if key != reference
        )
        methods = []
        if options["vascular"] and t1ce_kind is not None:
            if t1ce_kind not in {"acquired", "derived"} and not (t1ce_kind == "unknown" and "t1ce" in eclare_modalities):
                raise ValueError("血管提取需要实采或衍生的 T1ce。")
            if {"vascular_mask", "vascular_volume"} & resolved.keys():
                raise ValueError("请选择已有血管结果或执行新的血管提取。")
            steps.add("vascular")
            methods = _vascular_selection(config, report["vascular_methods"])

        infer_tumor = options["tumor_m2ftrans"]
        have_brain = "brain_mask" in resolved or infer_tumor or options["brain_extract"]
        if infer_tumor and (resolved.keys() & {"brain_mask", "tumor_mask"} or options["brain_extract"]):
            raise ValueError("M2FTrans 会生成脑掩膜和肿瘤掩膜。")
        if infer_tumor and resolved[reference]["source_kind"] == "synthetic":
            raise ValueError("M2FTrans 需要非合成的定稿参考影像。")
        if options["brain_extract"] and ("brain_mask" in resolved or "t1" not in modalities):
            raise ValueError("HD-BET 需要 T1 影像且会生成脑掩膜。")
        if options["recon_all_clinical"] and not eclare_modalities and not any(
            resolved[key]["source_kind"] in {"acquired", "derived"} for key in modalities
        ):
            raise ValueError("皮层重建需要实采或衍生的定稿影像。")
        if not have_brain and (not options["recon_all_clinical"] or "vascular" in steps):
            raise ValueError("请选择肿瘤分割、HD-BET 脑提取或已有脑掩膜。")

        label = config.get("label", "")
        if not isinstance(label, str):
            raise ValueError("病例名称须为文字。")
        prepared = {**options, "workflow": TWO_STAGE_WORKFLOW, "input_path": str(source), "modalities": resolved,
                    "output_dir": str(output_dir) if output_dir is not None else None, "label": sanitize_case_label(label),
                    "reference": reference, "working_grid_mm": working_grid_mm, "eclare_modalities": eclare_modalities,
                    "supersynth_targets": supersynth_targets, "register_requires_flirt": register_requires_flirt,
                    "steps": [step for step in STAGES if step in steps], "vascular_methods": methods,
                    "vascular_method": methods[0] if methods else None}
        return self._two_stage_tools(prepared, report)

    @staticmethod
    def _two_stage_tools(config, report):
        steps = set(config["steps"])
        if config.get("stage2_resumed"):
            steps -= STAGE1_STEPS
        if not config["register_requires_flirt"]:
            steps.discard("register")
        for step in report["steps"]:
            if step["id"] in steps and not step["available"]:
                raise ValueError(f"{step['label']}不可用。{step['reason']}")

        return config

    def _select_provider(self, stage, containers, docker_error="", *, selected=None):
        capability = "register" if stage == "mni" else stage
        if selected is not None and capability in LEGACY_FLAGS:
            tumor = capability == "tumor_m2ftrans"
            if tumor == (selected["image"] == M2FTRANS_IMAGE):
                if not selected.get(LEGACY_FLAGS[capability]):
                    raise ValueError(f"选定 Docker 容器缺少 {capability}。")
                return ProviderResolver.legacy_container(capability, selected)
        provider, reason = self._resolver().resolve(capability, containers, docker_error)
        if not provider:
            raise ValueError(f"{STAGES[stage]}不可用。{reason}")
        return provider

    def _execution_tools(self, job, config, cleanup, temporary):
        steps = set(config["steps"])
        if config.get("workflow") == TWO_STAGE_WORKFLOW:
            if config.get("stage2_resumed"):
                steps -= STAGE1_STEPS
            elif config.get("pause_after_stage1"):
                steps &= STAGE1_STEPS
            if not config["register_requires_flirt"]:
                steps.discard("register")
        else:
            affines = config.get("m2ftrans_affines", {})
            if "native_to_mni" in affines:
                steps.discard("mni")
            if config.get("m2ftrans_results") and (
                (config["modalities"].keys() & MODALITIES) - {config["reference"]}
            ) <= affines.keys():
                steps.discard("register")
        required = (steps & (set(CAPABILITIES) | {"mni"})) - {"vascular"}
        if not required:
            return {}
        containers, error = self._containers()
        requested = config.get("requested_container") if config.get("workflow") == TWO_STAGE_WORKFLOW else (
            config.get("requested_container", config.get("container"))
        )
        selected = next((item for item in containers if item.get("running") and requested in
                         (item["id"], item["name"])), None) if requested else None
        if requested and selected is None:
            raise ValueError("已选 Docker 容器在处理前停止或失联。")
        specs = {}
        legacy_scratch = {}
        for stage in STAGES:
            if stage not in required:
                continue
            provider = self._select_provider(stage, containers, error, selected=selected)
            directory = temporary
            if provider["kind"] in {"sif", "fsl-sif"}:
                self._check()
                provider["image_digest"] = f"sha256:{disk_sha256(provider['image'], cached=True)}"
                self._check()
            if provider["kind"] == "legacy-container":
                inspect = getattr(self.runner, "legacy_image_id", None)
                if inspect:
                    with suppress(ValueError, OSError):
                        provider["image_id"] = inspect(provider)
                if stage != "tumor_m2ftrans":
                    container_id = provider["id"]
                    if container_id not in legacy_scratch:
                        root = self.runner.scratch_root(provider)
                        if root is None:
                            raise ValueError(f"{provider.get('name', container_id)} 缺少可用的共享处理目录。")
                        legacy_scratch[container_id] = Path(cleanup.enter_context(
                            TemporaryDirectory(prefix=f".ecoloc-{job}-", dir=root)
                        ))
                    directory = legacy_scratch[container_id]
            specs[stage] = (provider, directory)
        return specs

    @staticmethod
    def _record_providers(provenance, tools, stages):
        details = provenance.setdefault("providers", {})
        for stage, (provider, _) in tools.items():
            if stage in stages:
                details[stage] = provider_info(provider)
                if provider["kind"] == "legacy-container" and stage != "tumor_m2ftrans":
                    provenance.setdefault("docker", {key: provider.get(key) for key in
                                          ("id", "image", "flirt_version", "dcm2niix_version")})

    def submit(self, config):
        return self._enqueue([self._preflight(config)])[0]

    def submit_batch(self, payload: dict) -> dict:
        if not isinstance(payload, dict):
            raise ValueError("批次配置须为 JSON 对象。")
        items = payload.get("items")
        if not isinstance(items, list) or not 1 <= len(items) <= BATCH_LIMIT:
            raise ValueError(f"批次须包含 1 至 {BATCH_LIMIT} 个病例配置。")
        skip_invalid = payload.get("skip_invalid", False)
        label = payload.get("batch_label", "")
        if not isinstance(skip_invalid, bool) or not isinstance(label, str):
            raise ValueError("批次名称须为文字，跳过无效项的选项须为布尔值。")
        output_dir = _normalize_output_dir(payload.get("output_dir"), self.root)
        batch_output_dir = str(output_dir) if output_dir is not None else None
        batch_id = "batch-" + uuid4().hex[:10]
        batch_label = sanitize_case_label(label)
        prepared, errors = [], []
        report = self._capabilities()
        for index, config in enumerate(items):
            try:
                job = self._preflight(config, report=report)
            except (ValueError, OSError, ImageFileError, EOFError) as exc:
                details = config if isinstance(config, dict) else {}
                error = {key: details[key] for key in ("patient_key", "label", "input_path") if isinstance(details.get(key), str)}
                errors.append({**error, "index": index, "error": str(exc)})
            else:
                if "output_dir" not in config:
                    job["output_dir"] = batch_output_dir
                prepared.append({**job, "batch_id": batch_id, "batch_label": batch_label})
        if errors and not skip_invalid:
            raise _BatchValidationError(errors)
        return {"batch_id": batch_id, "batch_label": batch_label, "output_dir": batch_output_dir,
                "submitted": self._enqueue(prepared), "errors": errors}

    def _enqueue(self, prepared):
        with self._condition:
            if self._closing.is_set():
                raise ValueError("流水线服务已关闭。")
            if not prepared:
                return []
            reserved = set()
            for item in self._store.list_jobs():
                if item["state"] in {"queued", "running", "cancelling", "awaiting_qc"}:
                    config = _job_config(item)
                    if config.get("archive_name"):
                        target_key = os.path.normcase(config.get("output_dir") or str(self.root))
                        reserved.add((target_key, config["archive_name"]))
            entries = []
            for config in prepared:
                job_id = uuid4().hex[:12]
                if config.get("stage2_resumed"):
                    self._stage1_handoff(job_id, config)
                    target_key = os.path.normcase(config.get("output_dir") or str(self.root))
                    key = target_key, config["archive_name"]
                    if key in reserved:
                        raise ValueError("此第一步病例已有正在处理的任务。")
                    reserved.add(key)
                elif (config.get("output_dir") or config.get("batch_id")
                        or config["workflow"] in {T1CE_WORKFLOW, TWO_STAGE_WORKFLOW}
                        or "vascular" in config["steps"]):
                    target_root = Path(config["output_dir"]) if config.get("output_dir") else self.root
                    target_key = os.path.normcase(str(target_root))
                    name = re.sub(r"[^a-z0-9_-]+", "-", config["label"].lower()).strip("-_")
                    base = f"sub-{name.removeprefix('sub-') or job_id}"
                    archive_name = base
                    suffix = job_id
                    while (target_key, archive_name) in reserved or os.path.lexists(target_root / archive_name):
                        archive_name = f"{base}-{suffix}"
                        suffix = uuid4().hex[:12]
                    reserved.add((target_key, archive_name))
                    config["archive_name"] = archive_name
                entries.append((job_id, config))
            jobs = self._store.add_jobs(entries)
            self._condition.notify_all()
        return [_public_job(job) for job in jobs]

    def list_jobs(self):
        return [_public_job(job) for job in self._store.list_jobs()]

    def get_job(self, job_id):
        return _public_job(self._store.get_job(job_id))

    def delete_job(self, job_id: str) -> dict:
        with self._condition:
            job = self._store.get_job(job_id)
            if job["state"] in {"queued", "running", "cancelling"}:
                raise ValueError("运行中或排队中的任务无法直接删除，请先取消任务。")
            self._store.delete_job(job_id)
        return {"deleted": True, "job_id": job_id}

    def cancel(self, job_id):
        with self._condition:
            job = self._store.get_job(job_id)
            if job["state"] == "queued":
                self._store.update(job_id, state="cancelled", log="排队任务已取消。")
            elif job["state"] == "awaiting_qc":
                self._store.update(job_id, state="cancelled", log="等待第一步质控的任务已取消。")
            elif job["state"] == "running":
                self._store.update(job_id, state="cancelling", log="正在停止此任务。")
                self._cancelled.set()
            return self.get_job(job_id)

    def _batch_jobs(self, batch_id):
        if not isinstance(batch_id, str) or not batch_id:
            raise ValueError("请选择有效的批次 ID。")
        jobs = [job for job in reversed(self._store.list_jobs()) if _job_config(job).get("batch_id") == batch_id]
        if not jobs:
            raise ValueError("找不到指定的流水线批次。")
        return jobs

    def cancel_batch(self, batch_id: str) -> dict:
        with self._condition:
            jobs = self._batch_jobs(batch_id)
            active = {job["id"] for job in jobs if job["state"] in {"queued", "running", "awaiting_qc"}}
            public = [self.cancel(job["id"]) if job["id"] in active else _public_job(job) for job in jobs]
        return {"batch_id": batch_id, "cancelled": len(active), "jobs": public}

    def delete_batch(self, batch_id: str) -> dict:
        with self._condition:
            jobs = self._batch_jobs(batch_id)
            if any(job["state"] in {"queued", "running", "cancelling"} for job in jobs):
                raise ValueError("该批次仍有运行中或排队中的任务，请先整批取消后再删除。")
            deleted_count = self._store.delete_jobs([job["id"] for job in jobs])
        return {"deleted": True, "batch_id": batch_id, "deleted_count": deleted_count}

    def retry(self, job_id):
        return self._enqueue([self._prepare_retry(self._store.get_job(job_id))])[0]

    def _stage1_handoff(self, job_id, config):
        stage1 = config.get("stage1_dir")
        if not stage1 or not config.get("archive_name"):
            raise ValueError("找不到第一步质控目录。")
        manifest = self._result_manifest(job_id, config)
        result = manifest.parents[1]
        if (Path(stage1) != result or result.resolve() != result or manifest.exists()
                or not (manifest.parent / "native_space").is_dir()
                or not (manifest.parent / "qc/stage1_provenance.json").is_file()):
            raise ValueError("第一步质控目录不存在、已发布或缺少定稿影像及来源记录。")
        return result

    @staticmethod
    def _owns_stage1(job, package):
        try:
            return (package / "native_space").is_dir() and json.loads(
                (package / "qc/stage1_provenance.json").read_text(encoding="utf-8")
            ).get("job_id") == job
        except (OSError, ValueError, AttributeError):
            return False

    def _mark_awaiting_qc(self, job, config, result):
        self._store.update(job, state="awaiting_qc", stage="stage1_qc", log=STAGE1_QC_LOG,
                           config={**config, "stage1_dir": str(result)})

    def _prepare_resume(self, job):
        if job["state"] != "awaiting_qc":
            raise ValueError("只有等待第一步质控的任务可以继续。")
        config = _job_config(job)
        self._stage1_handoff(job["id"], config)
        return {**config, "stage2_resumed": True}

    def resume_stage2(self, job_id: str) -> dict:
        with self._condition:
            if self._closing.is_set():
                raise ValueError("流水线服务已关闭。")
            config = self._prepare_resume(self._store.get_job(job_id))
            self._store.update(job_id, state="queued", stage="preflight", config=config)
            self._condition.notify_all()
            return self.get_job(job_id)

    def resume_batch_stage2(self, batch_id: str) -> dict:
        with self._condition:
            if self._closing.is_set():
                raise ValueError("流水线服务已关闭。")
            jobs = [job for job in self._batch_jobs(batch_id) if job["state"] == "awaiting_qc"]
            configs = [self._prepare_resume(job) for job in jobs]
            for job, config in zip(jobs, configs):
                self._store.update(job["id"], state="queued", stage="preflight", config=config)
            self._condition.notify_all()
            return {"batch_id": batch_id, "resumed": len(jobs), "jobs": [self.get_job(job["id"]) for job in jobs]}

    def _prepare_retry(self, previous, *, report=None):
        if previous["state"] not in {"failed", "cancelled"}:
            raise ValueError("只有失败或取消的任务可以重试。")
        config = _job_config(previous)
        if config.get("workflow") == TWO_STAGE_WORKFLOW and config.get("stage2_resumed"):
            self._stage1_handoff(previous["id"], config)
            return self._two_stage_tools(config, self._capabilities() if report is None else report)
        if config.get("workflow") == T1CE_WORKFLOW:
            config["mni"] = "mni" in config["steps"]
            config["vascular"] = "vascular" in config["steps"]
        else:
            config["container"] = config.get("requested_container", config.get("container"))
            config["modalities"] = {key: {"path": item.get("series_id") or item["path"], "source_kind": item["source_kind"]}
                                     for key, item in config.get("modalities", {}).items()
                                     if not (config.get("m2ftrans_results") and key in {"brain_mask", "tumor_labels"})}
        prepared = self._preflight(config, report=report)
        preserve = ("batch_id", "batch_label")
        if config.get("workflow") == TWO_STAGE_WORKFLOW:
            preserve += ("stage1_dir", "stage2_resumed")
        return {**prepared, **{key: config[key] for key in preserve if key in config}}

    def retry_batch(self, batch_id: str) -> dict:
        eligible = [job for job in self._batch_jobs(batch_id) if job["state"] in {"failed", "cancelled"}]
        prepared, errors = [], []
        if eligible:
            report = self._capabilities()
            for job in eligible:
                try:
                    prepared.append(self._prepare_retry(job, report=report))
                except (ValueError, OSError, ImageFileError, EOFError) as exc:
                    errors.append({"job_id": job["id"], "label": _public_job(job)["label"], "error": str(exc)})
        if errors:
            raise _BatchValidationError(errors)
        jobs = self._enqueue(prepared)
        return {"batch_id": batch_id, "retried": len(jobs), "jobs": jobs}

    def close(self):
        with self._condition:
            self._closing.set()
            self._condition.notify_all()
        with self._model_lock:
            if self._model_cancel_event is not None:
                self._model_cancel_event.set()
            download = self._model_download_thread
        if download is not None:
            download.join()
        self._worker.join()
        self._store.close()

    def _check(self):
        if self._cancelled.is_set() or self._closing.is_set():
            raise _Cancelled()

    def _stage(self, job, name):
        self._check()
        self._store.update(job, stage=name, log=STAGES[name])

    def _work(self):
        while True:
            with self._condition:
                if self._closing.is_set():
                    return
                job = next((item for item in reversed(self._store.list_jobs()) if item["state"] == "queued"), None)
                if job is None:
                    self._condition.wait()
                    continue
                job_id = job["id"]
                self._cancelled.clear()
                self._store.update(job_id, state="running", log="任务已开始。")
            try:
                self._execute(job_id, json.loads(job["config"]))
            except Exception as exc:
                with self._condition:
                    if self._cancelled.is_set():
                        self._store.update(job_id, state="cancelled", log="任务已取消，未发布病例。")
                    elif self._closing.is_set():
                        self._store.update(job_id, state="failed", error="服务关闭时任务中断，可重试。")
                    else:
                        message = str(exc) or type(exc).__name__
                        self._store.update(job_id, state="failed", error=message, log=message)

    def _run(self, job, command, *, docker=False, env=None):
        if job is not None:
            self._check()
        elif self._closing.is_set():
            raise ValueError("服务已关闭，无法生成脑室。")
        cancel = self._closing if job is None else self._cancelled
        command = list(map(str, command))
        if not docker:
            command = [sys.executable, "-c", CONTROL, *command]
        flags = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt" else {"start_new_session": True}
        with TemporaryDirectory(prefix="command-", dir=self.root / ".pipeline") as temporary:
            log_path = Path(temporary) / "log.txt"
            with log_path.open("wb") as output, subprocess.Popen(
                command, stdin=subprocess.PIPE,
                stdout=output, stderr=subprocess.STDOUT, env=env, **flags,
            ) as process:
                offset = 0

                def read_log():
                    nonlocal offset
                    if job is None:
                        return
                    size = log_path.stat().st_size
                    if size <= offset:
                        return
                    with log_path.open("rb") as stream:
                        stream.seek(max(offset, size - 10000))
                        log = stream.read(size - stream.tell()).decode("utf-8", errors="replace")
                    offset = size
                    lines = []
                    for line in log.replace("\r\n", "\n").split("\n"):
                        frames = line.rstrip().split("\r")
                        lines.append(next((frame for frame in reversed(frames) if frame.strip()), ""))
                    log = "\n".join(lines).strip()
                    if log:
                        self._store.append_command_log(job, log)

                try:
                    process.stdin.write(b"1")
                    process.stdin.flush()
                    while process.poll() is None:
                        read_log()
                        if cancel.wait(.15) or self._closing.is_set():
                            if job is None:
                                raise ValueError("服务已关闭，脑室生成已中断。")
                            raise _Cancelled()
                except BaseException:
                    if process.poll() is None:
                        process.stdin.close()
                        with suppress(subprocess.TimeoutExpired):
                            process.wait(timeout=5)
                        if process.poll() is None and os.name == "nt":
                            subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"],
                                           capture_output=True, timeout=10, check=False)
                        elif process.poll() is None:
                            with suppress(ProcessLookupError):
                                os.killpg(process.pid, signal.SIGKILL)
                        if process.poll() is None:
                            process.kill()
                    raise
                finally:
                    read_log()
                if process.returncode != 0:
                    if job is None:
                        with log_path.open("rb") as stream:
                            stream.seek(max(0, log_path.stat().st_size - 4000))
                            tail = stream.read().decode("utf-8", errors="replace").strip()
                        raise RuntimeError(f"mri_synthseg 执行失败（退出码 {process.returncode}）。{tail}")
                    raise RuntimeError(f"处理命令失败（退出码 {process.returncode}）。请查看任务日志。")

    def _execute(self, job, config):
        if config.get("workflow") == TWO_STAGE_WORKFLOW:
            return self._execute_two_stage(job, config)
        steps = config["steps"]
        with ExitStack() as cleanup:
            temporary = Path(cleanup.enter_context(TemporaryDirectory(prefix=f"{job}-", dir=self.root / ".pipeline")))
            tools = self._execution_tools(job, config, cleanup, temporary)
            tumor_container, _ = tools.get("tumor_m2ftrans", (None, temporary))
            archive = temporary / "archive" if config.get("archive_name") else None
            package = archive / "ecoloc" if archive else temporary / "case"
            native = package / "native_space"
            native.mkdir(parents=True)
            provenance = {"job_id": job, "qc_status": "pending_review", "modalities": {}, "steps": steps,
                          "reference_modality": config["reference"], "source_inputs": {}}
            self._record_providers(provenance, tools, steps)
            results_root = config.get("m2ftrans_results")
            m2f_files = {}
            m2f_affines = {}
            if results_root:
                m2f_qc, m2f_files = _m2ftrans_files(Path(results_root), config["reference"])
                moving = (config["modalities"].keys() & MODALITIES) - {config["reference"]}
                available_affines = _m2ftrans_affines(Path(results_root), config["reference"], moving)
                for key, value in config.get("m2ftrans_affines", {}).items():
                    path = available_affines.get(key)
                    if path != Path(value):
                        raise ValueError(f"{key} 的 M2FTrans 配准文件已变更。")
                    m2f_affines[key] = path
                provenance["brain_extract"] = {"source": "M2FTrans / BrainLes HD-BET", "reused": True}
                provenance["tumor"] = {
                    "source": "M2FTrans", "model": m2f_qc.get("model"),
                    "checkpoint_sha256": m2f_qc.get("checkpoint_sha256"),
                    "input_hashes_available": bool(m2f_qc.get("input_sha256")),
                }
            sources = {}
            if "dicom_convert" in steps:
                self._stage(job, "dicom_convert")
                converter, dicom_scratch = tools["dicom_convert"]
                dicom_source = self._prepare_dicom(converter, dicom_scratch, config)
            for key, item in config["modalities"].items():
                self._check()
                path = local_path(item["path"])
                if item["series_id"]:
                    converted = self._convert(job, converter, dicom_scratch, dicom_source, item["series_id"], key)
                    sources[key] = converted
                    series_hash = (dicom_scratch / f"dicom-{key}" / "series.sha256").read_text(encoding="ascii")
                    provenance["source_inputs"][key] = {"series_id": item["series_id"], "sha256": series_hash,
                                                         "converted_sha256": file_hash(converted)}
                    sidecar = converted.with_suffix("").with_suffix(".json")
                    if sidecar.is_file():
                        shutil.copyfile(sidecar, native / f"{key}_dicom.json")
                else:
                    input_path = Path(config["input_path"])
                    scope = input_path if input_path.is_dir() else input_path.parent
                    if key in m2f_files:
                        if path != m2f_files[key] or path != Path(item["path"]):
                            raise ValueError(f"{key} 的 M2FTrans 结果路径已变更。")
                    elif not path.is_relative_to(scope):
                        raise ValueError(f"{key} 的路径已越出选定输入目录。")
                    sources[key] = path
                    digest = file_hash(path)
                    if results_root:
                        expected = m2f_qc.get("input_sha256", {}).get(key)
                        if expected and digest != expected:
                            raise ValueError(f"{key} 与 M2FTrans 分割时的原始输入不一致。")
                    provenance["source_inputs"][key] = {"sha256": digest}
                if key in MODALITIES:
                    provenance["modalities"][key] = {"kind": item["source_kind"]}

            reference_key = config["reference"]
            reference_path = native / f"{reference_key}.nii.gz"
            if archive:
                source = sources[reference_key]
                suffix = match_volume_suffix(source.name)
                preserved = archive / "input" / f"{reference_key}{suffix}"
                preserved.parent.mkdir()
                shutil.copyfile(source, preserved)
                hashes = provenance["source_inputs"][reference_key]
                if file_hash(preserved) != hashes.get("converted_sha256", hashes["sha256"]):
                    raise ValueError("参考影像在复制期间发生变化，请重新提交任务。")
                sources[reference_key] = preserved
                provenance["modalities"][reference_key]["source"] = f"../input/{preserved.name}"
                sidecar = source.with_name(f"{source.name[:-len(suffix)]}.json")
                if sidecar.is_file() and not sidecar.is_symlink():
                    shutil.copyfile(sidecar, preserved.with_name(f"{reference_key}.json"))
            reference = _write_volume(sources[reference_key], reference_path)
            if "supersynth" in steps:
                self._stage(job, "supersynth")
                synthesizer, scratch = tools["supersynth"]
                synthetic = self._synthesize(job, synthesizer, scratch, reference_path)
                if archive:
                    shutil.copytree(scratch / "supersynth", archive / "derivatives/supersynth")
                sources.update(synthetic)
                provenance["workflow"] = T1CE_WORKFLOW
                provenance["supersynth"] = {"tool": "mri_super_synth", "runtime": "FreeSurfer 8.2.0",
                                             "device": "cpu", "source_modality": "t1ce",
                                             "parameters": {"mode": "invivo", "threads": self.threads}}
                for key, path in synthetic.items():
                    source = f"../derivatives/supersynth/{path.name}" if archive else "SuperSynth from acquired T1ce"
                    provenance["modalities"][key] = {"kind": "synthetic", "source": source}
                    provenance["source_inputs"][key] = {"sha256": file_hash(path)}
            if tumor_container:
                self._stage(job, "tumor_m2ftrans")
                inferred = self._infer_m2ftrans(job, tumor_container, sources, config["reference"], temporary)
                m2f_qc, inferred_masks = _m2ftrans_files(inferred, reference_key)
                m2f_affines = _m2ftrans_affines(inferred, reference_key, (sources.keys() & MODALITIES) - {reference_key})
                sources.update(inferred_masks)
                provenance["brain_extract"] = {"source": "M2FTrans / BrainLes HD-BET", "reused": True}
                provenance["tumor"] = {"source": "M2FTrans", "model": m2f_qc["model"],
                                       "checkpoint_sha256": m2f_qc["checkpoint_sha256"],
                                       "container": tumor_container.get("id"),
                                       "device": m2f_qc.get("gpu", tumor_container.get("device")),
                                       "parameters": {"reference": reference_key, "amp": m2f_qc.get("amp")}}
                atomic_json(package / "qc" / "m2ftrans.json", m2f_qc)
            have_tumor_result = bool(results_root or tumor_container)
            flirt_index = 0
            flirt_total = sum(key != reference_key and key in MODALITIES and key not in m2f_affines
                              for key in sources)
            if "register" in steps:
                self._stage(job, "register")
            for key, source in sources.items():
                self._check()
                if key == reference_key:
                    continue
                target = native / f"{key}.nii.gz"
                image = load_reference_volume(source)
                if key in MODALITIES and ("register" in steps or tumor_container):
                    if key in m2f_affines:
                        _warp_with_saved_affine(source, target, reference, m2f_affines[key], package, key)
                    elif tumor_container:
                        raise ValueError(f"M2FTrans 缺少 {key} 到 {reference_key} 的配准变换。")
                    else:
                        flirt_index += 1
                        algorithm = tools["register"][0].get("algorithm") or "FLIRT"
                        label = "FLIRT" if algorithm == "FSL FLIRT" else algorithm
                        self._store.update(job, log=f"{label} 配准 ({flirt_index}/{flirt_total})：{key} → {reference_key}")
                        self._flirt(job, *tools["register"], source, reference_path, target, package, key, dof=6)
                elif not same_grid(image, reference):
                    raise ValueError(f"{key} 与参考影像网格不同，需要先选择配准或提供已配准输入。")
                else:
                    _write_volume(source, target)

            brain_path = native / "brain_mask.nii.gz"
            if "brain_extract" in steps:
                self._stage(job, "brain_extract")
                self._run(job, [sys.executable, "-m", "ecoloc.backend.extract", "--t1", native / "t1.nii.gz",
                                "--weights", self._brain_weights(), "--out", temporary / "hdbet", "--threads", self.threads])
                shutil.copyfile(temporary / "hdbet" / "hd-bet-mask.nii.gz", brain_path)
                provenance["brain_extract"] = json.loads((temporary / "hdbet" / "verification.json").read_text(encoding="utf-8"))
            brain = MaskVolume.read(brain_path, "脑掩膜", reference=reference)
            tumor = native / "tumor_mask.nii.gz"
            tumor_labels = native / "tumor_labels.nii.gz"
            has_tumor = _write_tumor_regions(tumor_labels, reference) if have_tumor_result else tumor.is_file()
            lesion = MaskVolume.read(tumor, "病灶掩膜", reference=reference) if has_tumor else None
            mask = native / "vascular_mask.nii.gz"
            if mask.is_file():
                MaskVolume.read(mask, "血管掩膜", reference=reference)
            volume = native / "vascular_volume.nii.gz"
            if volume.is_file():
                VascularVolume3D.read(volume, reference=reference)
            manifest = {"reference": reference_path.relative_to(package).as_posix(), "brain": "native_space/brain_mask.nii.gz",
                        "stage": "待放置电极", "label": config["label"] or "预处理病例"}
            for field, path in (("tumor", tumor), ("vascular", mask), ("vascular_volume", volume)):
                if path.is_file() and (field != "tumor" or has_tumor):
                    manifest[field] = path.relative_to(package).as_posix()
            if "vascular" in steps:
                self._stage(job, "vascular")
                used = self._vascular(job, config, package, reference_path, brain_path, tumor if has_tumor else None,
                                      manifest)
                provenance["providers"]["vascular"] = {"methods": used}

            self._stage(job, "envelope")
            envelope_target = brain
            envelope_source = "brain_mask"
            if lesion is not None:
                envelope_target = MaskVolume("脑＋肿瘤", brain.mask | lesion.mask, brain.affine)
                envelope_source = "brain_mask + tumor"
            envelope = package / "envelope" / "placement-envelope.vtp"
            triangles = _save_envelope(envelope_target, envelope)
            manifest["surfaces"] = [{"path": envelope.relative_to(package).as_posix(), "frame": "scanner-ras",
                                     "pial": False, "placement_surface": True, "label": "默认贴合面"}]
            provenance["envelope"] = {
                "closing_mm": DEFAULT_ENVELOPE_CLOSING_MM, "smoothing_mm": DEFAULT_ENVELOPE_SMOOTH_MM,
                "triangles": triangles, "source": envelope_source,
            }
            if have_tumor_result:
                surfaces = native / "surfaces"
                surfaces.mkdir()
                brain.surface().save(surfaces / "brain_surface.vtp")
                if lesion is not None:
                    lesion.surface().save(surfaces / "tumor_mask.vtp")

            if "mni" in steps:
                self._stage(job, "mni")
                self._mni(job, *tools.get("mni", (None, temporary)), package, reference_path,
                          config.get("vascular_methods") or config.get("vascular_method"),
                          export_surfaces=have_tumor_result, saved_affine=m2f_affines.get("native_to_mni"))

            self._stage(job, "publish")
            if archive:
                (package / "placement").mkdir()
            atomic_json(package / "qc" / "provenance.json", provenance)
            atomic_json(package / "case.json", manifest)
            load_manifest(package / "case.json")
            source = archive or package
            result_manifest = self._result_manifest(job, config)
            result = result_manifest.parents[1 if archive else 0]
            published_log = "病例已发布，待人工质控。"
            with self._condition:
                self._check()
                _normalize_output_dir(config.get("output_dir"), self.root)
                result.parent.mkdir(parents=True, exist_ok=True)
                if os.path.lexists(result):
                    raise ValueError(f"发布目录已存在：{result}")
                try:
                    source.rename(result)
                except OSError:
                    if os.path.lexists(result):
                        raise ValueError(f"发布目录已存在：{result}") from None
                else:
                    self._record_publication(job, config, result_manifest, published_log)
                    return

            staging = result.parent / f".ecoloc-publish-{job}-{uuid4().hex[:8]}"
            staging.mkdir()
            try:
                shutil.copytree(source, staging, dirs_exist_ok=True)
                with self._condition:
                    self._check()
                    if os.path.lexists(result):
                        raise ValueError(f"发布目录已存在：{result}")
                    staging.rename(result)
                    self._record_publication(job, config, result_manifest, published_log)
            except BaseException:
                shutil.rmtree(staging, ignore_errors=True)
                raise

    def _execute_two_stage(self, job, config):
        resumed = config.get("stage2_resumed", False)
        if resumed:
            stage1 = self._stage1_handoff(job, config)
            config = self._two_stage_tools(config, self._capabilities())
        with ExitStack() as cleanup:
            temporary = Path(cleanup.enter_context(TemporaryDirectory(prefix=f"{job}-", dir=self.root / ".pipeline")))
            tools = self._execution_tools(job, config, cleanup, temporary)

            archive = temporary / "archive"
            package = archive / "ecoloc"
            if resumed:
                shutil.copytree(stage1, archive)
                provenance = json.loads((package / "qc/stage1_provenance.json").read_text(encoding="utf-8"))
            else:
                provenance = self._finalize_stage1(job, config, archive, temporary, tools)
                if config["pause_after_stage1"]:
                    self._publish_two_stage(job, config, archive, awaiting_qc=True)
                    return

            provenance = {**provenance, "job_id": job, "stage1_job_id": provenance["job_id"],
                          "qc_status": "pending_review"}
            self._record_providers(provenance, tools, set(config["steps"]) - STAGE1_STEPS)
            self._generate_stage2(job, config, package, temporary, tools, provenance)
            self._publish_two_stage(job, config, archive)

    def _finalize_stage1(self, job, config, archive, temporary, tools):
        steps = config["steps"]
        package = archive / "ecoloc"
        native = package / "native_space"
        native.mkdir(parents=True)
        (archive / "input").mkdir()
        provenance = {"job_id": job, "workflow": TWO_STAGE_WORKFLOW, "steps": steps, "modalities": {},
                      "source_inputs": {}, "transforms": {}, "reference_modality": config["reference"]}
        self._record_providers(provenance, tools, STAGE1_STEPS)
        register = tools.get("register", (None, temporary))

        if "dicom_convert" in steps:
            self._stage(job, "dicom_convert")
            converter, dicom_scratch = tools["dicom_convert"]
            dicom_source = self._prepare_dicom(converter, dicom_scratch, config)
        scope = local_path(config["input_path"])
        if scope.is_file():
            scope = scope.parent
        sources = {}
        for key, item in config["modalities"].items():
            self._check()
            source = local_path(item["path"])
            if not source.is_relative_to(scope):
                raise ValueError(f"{key} 的路径已越出选定输入目录。")
            metadata = {}
            if item["series_id"]:
                source = self._convert(job, converter, dicom_scratch, dicom_source, item["series_id"], key)
                metadata["series_id"] = item["series_id"]
                metadata["series_sha256"] = (dicom_scratch / f"dicom-{key}/series.sha256").read_text(encoding="ascii").strip()
            suffix = match_volume_suffix(source.name)
            preserved = archive / "input" / f"{key}{suffix}"
            digest = file_hash(source)
            shutil.copyfile(source, preserved)
            if file_hash(preserved) != digest:
                raise ValueError(f"{key} 在复制期间发生变化，请重新提交任务。")
            metadata.update(path=f"../input/{preserved.name}", sha256=digest)
            sidecar = source.with_name(f"{source.name[:-len(suffix)]}.json")
            if sidecar.is_file() and not sidecar.is_symlink():
                saved_sidecar = preserved.with_name(f"{key}.json")
                digest = file_hash(sidecar)
                shutil.copyfile(sidecar, saved_sidecar)
                if file_hash(saved_sidecar) != digest:
                    raise ValueError(f"{key} 的采集信息在复制期间发生变化，请重新提交任务。")
                metadata.update(sidecar=f"../input/{saved_sidecar.name}", sidecar_sha256=digest)
            provenance["source_inputs"][key] = metadata
            sources[key] = preserved
            if key in MODALITIES:
                provenance["modalities"][key] = {"kind": item["source_kind"], "source": metadata["path"]}

        reference_key = config["reference"]
        original_reference = load_reference_volume(sources[reference_key])
        if "eclare" in steps:
            self._stage(job, "eclare")
            eclare, _ = tools["eclare"]
            image_id = eclare["image_id"]
            provenance["eclare"] = {}
            modalities = config["eclare_modalities"]
            for index, key in enumerate(modalities, 1):
                self._check()
                original = load_reference_volume(sources[key])
                self._store.update(job, log=f"ECLARE 超分 ({index}/{len(modalities)})：{key}")
                output = self._run_eclare(job, image_id if eclare["kind"] == "legacy-image" else eclare,
                                          sources[key], temporary / f"eclare-{key}")
                reconstructed = load_reference_volume(output)
                details = {"image": eclare["image"], "image_id": image_id, "device": eclare["device"],
                           "parameters": {"gpu_id": 0}, "provider": provider_info(eclare),
                           "input_sha256": provenance["source_inputs"][key]["sha256"],
                           "original_spacing_mm": nib.affines.voxel_sizes(original.affine).tolist(),
                           "output_spacing_mm": nib.affines.voxel_sizes(reconstructed.affine).tolist()}
                provenance["eclare"][key] = details
                provenance["modalities"][key].update(kind="derived", method="ECLARE")
                sources[key] = output
                self._store.update(job, log=f"ECLARE 超分完成 ({index}/{len(modalities)})：{key}")

        reference_path = native / f"{reference_key}.nii.gz"
        grid_mm = config["working_grid_mm"]
        if grid_mm is not None:
            source_image = load_reference_volume(sources[reference_key])
            values = _volume_values(source_image, dtype=np.float32)
            if not np.isfinite(values).all():
                raise ValueError(f"{reference_key} 含无效强度体素。")
            working = nib.Nifti1Image(values, source_image.affine)
            reference = resample_from_to(working, _working_grid(original_reference, grid_mm), order=1)
            reference.header.set_xyzt_units("mm")
            nib.save(reference, reference_path)
            provenance["transforms"][reference_key] = {"method": "linear resampling in scanner RAS"}
        else:
            reference = _write_volume(sources[reference_key], reference_path)

        finalized = {reference_key: reference_path}
        if "supersynth" in steps:
            self._stage(job, "supersynth")
            if reference_key != "t1ce":
                source = sources["t1ce"]
                finalized["t1ce"] = self._align_stage1_volume(job, *register, package, "t1ce", source,
                                                              load_reference_volume(source), reference_path,
                                                              reference, provenance)
            synthetic = self._synthesize(job, *tools["supersynth"], finalized["t1ce"])
            derivatives = archive / "derivatives" / "supersynth"
            derivatives.mkdir(parents=True)
            provenance["supersynth"] = {"tool": "mri_super_synth", "runtime": "FreeSurfer 8.2.0", "device": "cpu",
                                        "source_modality": "t1ce", "input_sha256": file_hash(finalized["t1ce"]),
                                        "targets": config["supersynth_targets"],
                                        "parameters": {"mode": "invivo", "threads": self.threads}}
            for key in config["supersynth_targets"]:
                target = derivatives / synthetic[key].name
                shutil.copyfile(synthetic[key], target)
                sources[key] = target
                provenance["modalities"][key] = {"kind": "synthetic",
                                                 "source": f"../derivatives/supersynth/{target.name}"}

        if "register" in steps:
            self._stage(job, "register")
        pending = {key: load_reference_volume(source) for key, source in sources.items() if key not in finalized}
        moving_keys = [key for key, image in pending.items() if key in MODALITIES and not same_grid(image, reference)]
        flirt_progress = {key: (index, len(moving_keys)) for index, key in enumerate(moving_keys, 1)}
        for key, image in pending.items():
            self._check()
            finalized[key] = self._align_stage1_volume(job, *register, package, key, sources[key], image,
                                                       reference_path, reference, provenance,
                                                       progress=flirt_progress.get(key))
        provenance["finalized_modalities"] = {}
        for key in provenance["modalities"]:
            path = finalized[key].relative_to(package).as_posix()
            provenance["finalized_modalities"][key] = path
            provenance["modalities"][key].update(path=path, sha256=file_hash(finalized[key]))
        provenance["source_kinds"] = {key: item["kind"] for key, item in provenance["modalities"].items()}
        provenance["working_grid"] = {"requested_spacing_mm": grid_mm, "shape": list(reference.shape),
                                      "spacing_mm": nib.affines.voxel_sizes(reference.affine).tolist(),
                                      "affine": reference.affine.tolist()}
        atomic_json(package / "qc" / "stage1_provenance.json", provenance)
        return provenance

    def _align_stage1_volume(self, job, container, scratch, package, key, source, image, reference_path, reference,
                             provenance, *, progress=None):
        target = reference_path.with_name(f"{key}.nii.gz")
        if same_grid(image, reference):
            _write_volume(source, target)
        elif key in MODALITIES:
            if container is None:
                raise ValueError(f"{key} 的网格已变更，需要可用的 FSL FLIRT。")
            index, total = progress or (1, 1)
            reference_key = provenance["reference_modality"]
            algorithm = container.get("algorithm") or "FSL FLIRT"
            label = "FLIRT" if algorithm == "FSL FLIRT" else algorithm
            self._store.update(job, log=f"{label} 配准 ({index}/{total})：{key} → {reference_key}")
            self._flirt(job, container, scratch, source, reference_path, target, package, key, dof=6)
            provenance["transforms"][key] = {
                "method": f"{algorithm} rigid",
                "parameters": {"dof": 6, "threads": self.threads},
                "scaled_voxel_mm": f"transforms/{key}_flirt_scaled_voxel_mm.mat",
                "scanner_ras": f"transforms/{key}_scanner_ras.txt",
            }
        else:
            raise ValueError(f"{key} 与定稿参考影像网格不同，请提供已配准的掩膜或血管体积。")
        return target

    def _run_eclare(self, job, image_id, source, directory):
        output = directory / "output"
        (output / ".tmp").mkdir(parents=True)
        if not source.name.lower().endswith(".nii.gz"):
            staged = directory / "volume.nii.gz"
            _write_volume(source, staged)
            source = staged
        if isinstance(image_id, dict):
            inputs = directory / "input"
            inputs.mkdir()
            shutil.copyfile(source, inputs / "volume.nii.gz")
            self._run_isolated(job, image_id, inputs, output, [
                "eclare", "--in-fpath", "/input/volume.nii.gz", "--out-dir", "/output", "--gpu-id", "0",
            ])
        else:
            name = f"ecoloc-eclare-{uuid4().hex}"
            try:
                self._run(job, self.runner.eclare_command(image_id, name, source, output), docker=True)
            except BaseException:
                with suppress(ValueError, OSError):
                    self.runner.remove_eclare_job(name)
                raise
        self._check()
        results = [path for path in output.iterdir() if path.is_file() and path.name.lower().endswith((".nii", ".nii.gz"))]
        if len(results) != 1:
            raise ValueError("ECLARE 没有生成唯一的三维 NIfTI 影像。")
        result = results[0]
        image = load_reference_volume(result)
        dtype = image.get_data_dtype()
        convert = dtype.kind == "f" and dtype.itemsize == 8
        values = _volume_values(image, dtype=np.float32 if convert else None)
        if not np.isfinite(values).all():
            raise ValueError("ECLARE 重建影像含无效体素。")
        if convert:
            converted = type(image)(values, image.affine, header=image.header, dtype=np.float32)
            with TemporaryDirectory(dir=directory) as temporary:
                staged = Path(temporary) / result.name
                nib.save(converted, staged)
                staged.replace(result)
        return result

    def _generate_stage2(self, job, config, package, temporary, tools, provenance):
        steps = config["steps"]
        source_kinds = provenance["source_kinds"]
        reference_key = config["reference"]
        native = package / "native_space"
        reference_path = native / f"{reference_key}.nii.gz"
        reference = load_reference_volume(reference_path)
        if config.get("stage2_resumed"):
            for key in source_kinds:
                if key not in MODALITIES or not same_grid(load_reference_volume(native / f"{key}.nii.gz"), reference):
                    raise ValueError(f"{key} 与第一步定稿参考网格不同。")
        brain_path = native / "brain_mask.nii.gz"
        tumor_path = native / "tumor_mask.nii.gz"
        saved_affine = None
        if "brain_extract" in steps:
            self._stage(job, "brain_extract")
            extraction = temporary / "hdbet"
            self._run(job, [sys.executable, "-m", "ecoloc.backend.extract", "--t1", native / "t1.nii.gz",
                            "--weights", self._brain_weights(), "--out", extraction, "--threads", self.threads])
            shutil.copyfile(extraction / "hd-bet-mask.nii.gz", brain_path)
            provenance["brain_extract"] = json.loads((extraction / "verification.json").read_text(encoding="utf-8"))
        if "tumor_m2ftrans" in steps:
            self._stage(job, "tumor_m2ftrans")
            inputs = {key: native / f"{key}.nii.gz" for key in MODALITY_ORDER
                      if key in source_kinds and source_kinds[key] != "synthetic"}
            tumor_container, _ = tools["tumor_m2ftrans"]
            inferred = self._infer_m2ftrans(job, tumor_container, inputs, reference_key, temporary)
            m2f_qc, masks = _m2ftrans_files(inferred, reference_key)
            for key, source in masks.items():
                if not same_grid(load_reference_volume(source), reference):
                    raise ValueError(f"M2FTrans {key} 与定稿参考影像网格不同。")
                _write_volume(source, native / f"{key}.nii.gz")
            _write_tumor_regions(native / "tumor_labels.nii.gz", reference)
            saved_affine = _m2ftrans_affines(inferred, reference_key, ()).get("native_to_mni")
            provenance["brain_extract"] = {"source": "M2FTrans / BrainLes HD-BET"}
            provenance["tumor"] = {"source": "M2FTrans", "model": m2f_qc.get("model"),
                                   "checkpoint_sha256": m2f_qc.get("checkpoint_sha256"),
                                   "container": tumor_container.get("id"),
                                   "device": m2f_qc.get("gpu", tumor_container.get("device")),
                                   "parameters": {"reference": reference_key, "amp": m2f_qc.get("amp")},
                                   "input_sha256": {key: file_hash(path) for key, path in inputs.items()}}
            atomic_json(package / "qc" / "m2ftrans.json", m2f_qc)
        brain = MaskVolume.read(brain_path, "脑掩膜", reference=reference) if brain_path.is_file() else None
        lesion = None
        if tumor_path.is_file() and np.any(np.asarray(load_reference_volume(tumor_path).dataobj)):
            lesion = MaskVolume.read(tumor_path, "病灶掩膜", reference=reference)
        manifest = {"reference": reference_path.relative_to(package).as_posix(), "brain": "native_space/brain_mask.nii.gz",
                    "stage": "待放置电极", "label": config["label"] or "预处理病例"}
        if lesion is not None:
            manifest["tumor"] = "native_space/tumor_mask.nii.gz"
        for field, filename, volume_type in (("vascular", "vascular_mask", MaskVolume),
                                             ("vascular_volume", "vascular_volume", VascularVolume3D)):
            path = native / f"{filename}.nii.gz"
            if path.is_file():
                if volume_type is MaskVolume:
                    MaskVolume.read(path, "血管掩膜", reference=reference)
                else:
                    VascularVolume3D.read(path, reference=reference)
                manifest[field] = path.relative_to(package).as_posix()

        t1ce_path = native / "t1ce.nii.gz"
        if "vascular" in steps and t1ce_path.is_file():
            self._stage(job, "vascular")
            if brain is None:
                raise ValueError("血管提取需要已定稿的脑掩膜。")
            used = self._vascular(job, config, package, reference_path, brain_path, tumor_path if lesion is not None else None,
                                  manifest)
            provenance["providers"]["vascular"] = {"methods": used}
            provenance["vascular"] = {"methods": config["vascular_methods"], "t1ce_source_kind": source_kinds["t1ce"],
                                      "t1ce_sha256": file_hash(t1ce_path), "brain_sha256": file_hash(brain_path),
                                      "tumor_sha256": file_hash(tumor_path) if lesion is not None else None}

        aseg_brain, cortical_surfaces = None, []
        if "recon_all_clinical" in steps:
            self._stage(job, "recon_all_clinical")
            aseg_brain, cortical_surfaces = self._reconstruct_cortex(job, *tools["recon_all_clinical"], package, reference,
                                                                   source_kinds, provenance, lesion=lesion, manifest=manifest)
        if brain is None:
            if aseg_brain is None:
                raise ValueError("未生成定稿参考网格上的脑掩膜。")
            brain = aseg_brain
            shutil.copyfile(package / "envelope" / "aseg-brain-mask.nii.gz", brain_path)

        self._stage(job, "envelope")
        envelope_brain = aseg_brain if aseg_brain is not None else brain
        if lesion is not None:
            envelope_target = MaskVolume("脑＋肿瘤", envelope_brain.mask | lesion.mask, envelope_brain.affine)
            envelope_source = "ASEG + tumor" if aseg_brain is not None else "brain_mask + tumor"
        else:
            envelope_target = envelope_brain
            envelope_source = "ASEG" if aseg_brain is not None else "brain_mask"
        envelope = package / "envelope" / "placement-envelope.vtp"
        triangles = _save_envelope(envelope_target, envelope)
        placement = {"path": envelope.relative_to(package).as_posix(), "frame": "scanner-ras", "pial": False,
                     "placement_surface": True, "label": "默认贴合面"}
        manifest["surfaces"] = [placement, *cortical_surfaces]
        provenance["envelope"] = {
            "closing_mm": DEFAULT_ENVELOPE_CLOSING_MM, "smoothing_mm": DEFAULT_ENVELOPE_SMOOTH_MM,
            "triangles": triangles, "source": envelope_source,
        }
        if "tumor_m2ftrans" in steps:
            surfaces = native / "surfaces"
            surfaces.mkdir(exist_ok=True)
            brain.surface().save(surfaces / "brain_surface.vtp")
            if lesion is not None:
                lesion.surface().save(surfaces / "tumor_mask.vtp")
        if "mni" in steps:
            self._stage(job, "mni")
            self._mni(job, *tools.get("mni", (None, temporary)), package, reference_path,
                      config["vascular_methods"] if "vascular" in provenance else [],
                      export_surfaces=bool(cortical_surfaces) or "tumor_m2ftrans" in steps, saved_affine=saved_affine)

        self._stage(job, "publish")
        (package / "placement").mkdir(exist_ok=True)
        atomic_json(package / "qc" / "provenance.json", provenance)
        atomic_json(package / "case.json", manifest)
        load_manifest(package / "case.json")

    def _reconstruct_cortex(self, job, container, scratch, package, reference, source_kinds, provenance,
                            *, lesion=None, manifest=None):
        key = next((key for kind in ("acquired", "derived") for key in MODALITY_ORDER
                    if source_kinds.get(key) == kind), None)
        if key is None:
            raise ValueError("皮层重建需要实采或衍生的定稿影像。")
        directory = scratch / "recon-clinical"
        subjects = directory / "subjects"
        subjects.mkdir(parents=True)
        source = directory / f"{key}.nii.gz"
        shutil.copyfile(package / "native_space" / source.name, source)
        if self._is_unified(container):
            inputs = directory / "input"
            inputs.mkdir()
            source.replace(inputs / source.name)
            source = inputs / source.name
            self._run_isolated(job, container, inputs, subjects, [
                "recon-all-clinical.sh", "-i", f"/input/{source.name}", "-subjid", job,
                "-sdir", "/output", "-threads", str(self.threads),
            ])
        else:
            self._run(job, self.runner.recon_clinical_command(container, directory, source, subjects, job, self.threads),
                      docker=True)
        output = subjects / job
        aseg = load_reference_volume(output / "mri" / "aseg.mgz")
        aligned_aseg, ventricles, ventricle_mesh = extract_ventricles_from_aseg(
            aseg, reference, tumor_mask=lesion.mask if lesion is not None else None,
        )
        norm = load_reference_volume(output / "mri" / "norm.mgz")
        aligned = nib.Nifti1Image((np.asarray(aligned_aseg.dataobj) > 0).astype(np.uint8), reference.affine)
        aligned.header.set_xyzt_units("mm")
        envelope = package / "envelope"
        envelope.mkdir()
        nib.save(aligned_aseg, package / ENVELOPE_ASEG_LABELS)
        mask_path = envelope / "aseg-brain-mask.nii.gz"
        nib.save(aligned, mask_path)
        brain = MaskVolume.read(mask_path, "ASEG 脑掩膜", reference=reference)

        directory = package / "native_space" / "surfaces"
        directory.mkdir()
        counts, surfaces = {}, []
        discovered, exported = {}, {}
        for kind, labels in (("pial", ("左半球皮层", "右半球皮层")), ("white", ("左半球白质", "右半球白质"))):
            for side, label in zip(("lh", "rh"), labels):
                self._check()
                mesh = read_fs_surface(output / "surf" / f"{side}.{kind}", norm)
                if not mesh.n_cells or not np.isfinite(mesh.points).all():
                    raise ValueError(f"FreeSurfer {side}.{kind} 表面无效。")
                target = directory / f"{side}_{kind}.vtp"
                mesh.save(target)
                counts[f"{side}.{kind}"] = mesh.n_points
                definition = {"path": target.relative_to(package).as_posix(), "frame": "scanner-ras",
                              "pial": kind == "pial", "placement_surface": False, "label": label,
                              "hemisphere": side}
                topology = (side, mesh.n_points)
                if topology not in discovered:
                    discovered[topology] = discover_fs_annots(output / "label", side, mesh.n_points)
                parcellations = []
                for source_annot, atlas_id, display_label in discovered[topology]:
                    side_exports = exported.setdefault(side, {})
                    if atlas_id not in side_exports:
                        target_annot = directory / f"{side}.{atlas_id}.annot"
                        shutil.copyfile(source_annot, target_annot)
                        side_exports[atlas_id] = {"id": atlas_id, "label": display_label,
                                                  "path": target_annot.relative_to(package).as_posix()}
                    parcellations.append(side_exports[atlas_id])
                if parcellations:
                    definition["parcellations"] = parcellations
                surfaces.append(definition)
        provenance["recon_all_clinical"] = {"source_modality": key, "source_kind": source_kinds[key],
                                            "input_sha256": file_hash(source), "surface_vertex_counts": counts,
                                            "parameters": {"threads": self.threads},
                                            "parcellations": {side: list(entries.values())
                                                              for side, entries in exported.items()}}
        if ventricles is not None:
            fields = write_ventricle_assets(package, ventricles, ventricle_mesh)
            if manifest is not None:
                manifest.update(fields)
            provenance["recon_all_clinical"]["ventricles"] = {
                "voxels": int(np.count_nonzero(ventricles.mask)), "triangles": int(ventricle_mesh.n_faces),
                "tumor_excluded": lesion is not None,
            }
        return brain, surfaces

    @staticmethod
    def _stage1_backup(job, result):
        return result.parent / f".ecoloc-stage1-backup-{job}"

    def _publish_two_stage(self, job, config, source, *, awaiting_qc=False):
        manifest = self._result_manifest(job, config)
        result = manifest.parents[1]
        _normalize_output_dir(config.get("output_dir"), self.root)
        result.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=f".ecoloc-publish-{job}-", dir=result.parent) as directory:
            staging = Path(directory) / "archive"
            try:
                source.rename(staging)
            except OSError:
                shutil.copytree(source, staging)
            with self._condition:
                self._check()
                _normalize_output_dir(config.get("output_dir"), self.root)
                backup = None
                if config.get("stage2_resumed"):
                    self._stage1_handoff(job, config)
                    backup = self._stage1_backup(job, result)
                    if os.path.lexists(backup):
                        raise ValueError(f"第一步备份目录已存在：{backup}")
                    result.rename(backup)
                elif os.path.lexists(result):
                    raise ValueError(f"发布目录已存在：{result}")
                try:
                    staging.rename(result)
                    try:
                        if awaiting_qc:
                            self._mark_awaiting_qc(job, config, result)
                        else:
                            self._record_publication(job, config, manifest, "病例已发布，待人工质控。")
                    except BaseException:
                        result.rename(staging)
                        raise
                except BaseException:
                    if backup is not None:
                        backup.rename(result)
                    raise
            if backup is not None:
                shutil.rmtree(backup, ignore_errors=True)

    @staticmethod
    def _is_unified(provider):
        return provider is not None and provider.get("kind") in {"tools", "infer", "freesurfer", "sif", "fsl-sif"}

    def _run_isolated(self, job, provider, inputs, output, args):
        name = f"ecoloc-job-{job if job is not None else uuid4().hex[:12]}-{uuid4().hex}"
        command = self.runner.isolated_command(provider, name, inputs, output, args)
        try:
            self._run(job, command, docker=True)
        except BaseException:
            if command[0] == "docker":
                try:
                    self.runner.remove_isolated_job(name)
                except (ValueError, OSError) as exc:
                    if job is not None:
                        self._store.update(job, log=f"任务容器清理失败：{exc}")
            raise
        if job is not None:
            self._check()

    def _prepare_dicom(self, provider, scratch, config):
        source = local_path(config["input_path"])
        if self._is_unified(provider):
            inputs = scratch / "dicom-input"
            inputs.mkdir()
            stage_dicom_source(source, inputs, check=self._check)
            return inputs
        if not self.runner.mapped_path(provider, source):
            return stage_dicom_source(source, scratch, check=self._check)
        return source

    def _convert(self, job, container, scratch, source, series_id, key):
        directory = scratch / f"dicom-{key}"
        voxels = scratch / f"nifti-{key}"
        directory.mkdir()
        voxels.mkdir()
        if self._is_unified(container):
            self._run_isolated(job, container, source, voxels, ["dicom-convert", "--series", series_id])
            shutil.move(voxels / "series.sha256", directory / "series.sha256")
        else:
            self._convert_legacy(job, container, scratch, source, series_id, directory, voxels)
        results = list(voxels.glob("*.nii.gz"))
        if len(results) != 1:
            raise ValueError("所选 DICOM 序列没有产生唯一三维体积。请核对多回波、派生图像或定位像。")
        load_reference_volume(results[0])
        return results[0]

    def _convert_legacy(self, job, container, scratch, source, series_id, directory, voxels):
        original = self.runner.mapped_path(container, source)
        if not original:
            raise ValueError("所选 DICOM 来源当前不在既有容器挂载目录中。")
        stage = [EXECUTABLE, "-c", DICOM_SCRIPT, "stage", original, series_id, self.runner.mapped_path(container, directory)]
        self._run(job, self.runner.command(container, stage), docker=True)
        conversion = ["dcm2niix", "-g", "i", "-b", "y", "-ba", "y", "-z", "y", "-f", "volume",
                      "-o", self.runner.mapped_path(container, voxels), self.runner.mapped_path(container, directory)]
        self._run(job, self.runner.fsl_command(container, scratch, conversion), docker=True)

    def _infer_m2ftrans(self, job, container, sources, reference, temporary):
        staged = temporary / "m2ftrans-input"
        staged.mkdir()
        for name, source in sources.items():
            self._check()
            if name in MODALITIES:
                _write_volume(source, staged / f"{name}.nii.gz")
        if self._is_unified(container):
            result = temporary / "m2ftrans-result"
            result.mkdir()
            self._run_isolated(job, container, staged, result, [
                "m2ftrans", "--input", "/input", "--output", "/output", "--reference", reference,
            ])
            return result
        directory = f"/tmp/ecoloc-{uuid4().hex}"
        scratch = f"{directory}/tmp"
        container_id = container["id"]
        try:
            self._run(job, self.runner.command(container, [
                EXECUTABLE, "-c", "from pathlib import Path\nimport sys\n"
                "job = Path(sys.argv[1])\njob.mkdir(mode=0o700)\n(job / 'tmp').mkdir(mode=0o700)", directory,
            ]), docker=True)
            self._run(job, ["docker", "cp", str(staged), f"{container_id}:{directory}/input"])
            self._run(job, self.runner.command(container, [
                EXECUTABLE, "-u", "/app/run.py", "--reference", reference,
                "--input", f"{directory}/input", "--output", f"{directory}/results", "--checkpoint", M2FTRANS_CHECKPOINT,
            ], env={"TMPDIR": scratch, "TEMP": scratch, "TMP": scratch}), docker=True)
            result = temporary / "m2ftrans-result"
            result.mkdir()
            files = ["brain_mask_native.nii.gz", "segmentation_native.nii.gz", "qc.json"]
            for name in sorted((sources.keys() & MODALITIES) - {reference}):
                transform = f"work/transformations/{name}/1_M_co__{reference}__{name}.mat"
                files.append(transform)
            for name in files:
                destination = result / name
                destination.parent.mkdir(parents=True, exist_ok=True)
                self._run(job, ["docker", "cp", f"{container_id}:{directory}/results/{name}", str(destination)])
            return result
        finally:
            try:
                self.runner.remove_m2ftrans_job(container, directory)
            except ValueError as exc:
                self._store.update(job, log=f"M2FTrans 暂存目录清理失败：{exc}")

    def _synthesize(self, job, container, scratch, reference):
        source, output = scratch / "t1ce.nii.gz", scratch / "supersynth"
        shutil.copyfile(reference, source)
        output.mkdir()
        parameters = ["--mode", "invivo", "--device", "cpu", "--threads", str(self.threads)]
        if self._is_unified(container):
            inputs = scratch / "supersynth-input"
            inputs.mkdir()
            source.replace(inputs / source.name)
            self._run_isolated(job, container, inputs, output, [
                "mri_super_synth", "--i", "/input/t1ce.nii.gz", "--o", "/output", *parameters,
            ])
        else:
            self._run(job, self.runner.supersynth_command(container, scratch, [
                "--i", self.runner.mapped_path(container, source), "--o", self.runner.mapped_path(container, output),
                *parameters,
            ]), docker=True)
        paths = {key: output / name for key, name in SYNTH_FILES.items()}
        for key, path in paths.items():
            if not path.is_file():
                raise ValueError(f"SuperSynth 未生成 {key} 影像。")
            values = np.asarray(load_reference_volume(path).dataobj)
            if not np.isfinite(values).all() or np.min(values) == np.max(values):
                raise ValueError(f"SuperSynth 生成的 {key} 影像无效。")
        return paths

    def _flirt(self, job, container, scratch, moving, fixed, target, package, key, *, dof):
        registration = scratch
        if self._is_unified(container):
            registration = scratch / f"register-{key}"
            (registration / "input").mkdir(parents=True)
            (registration / "output").mkdir()
        inputs = registration / "input" if self._is_unified(container) else registration
        moving_path, fixed_path = inputs / f"moving-{key}.nii.gz", inputs / f"fixed-{key}.nii.gz"
        output, matrix = registration / f"aligned-{key}.nii.gz", registration / f"transform-{key}.mat"
        moving_image = load_reference_volume(moving)
        fixed_image = _write_volume(fixed, fixed_path, dtype=np.float32)
        moving_zooms = nib.affines.voxel_sizes(moving_image.affine)
        fixed_zooms = nib.affines.voxel_sizes(fixed_image.affine)
        target_spacing = float(min(fixed_zooms))
        reduce_moving = (min(moving_zooms) < target_spacing * 0.75
                         and int(np.prod(moving_image.shape)) > LARGE_VOLUME_VOXELS)
        values = _volume_values(moving_image, dtype=np.float32)
        if not np.isfinite(values).all():
            raise ValueError(f"{Path(moving).name} 含无效强度或掩膜体素。")
        flirt_moving_image = nib.Nifti1Image(values, moving_image.affine)
        del values
        if reduce_moving:
            flirt_moving_image = resample_from_to(flirt_moving_image, _working_grid(moving_image, target_spacing), order=1)
        flirt_moving_image.header.set_xyzt_units("mm")
        nib.save(flirt_moving_image, moving_path)
        flirt_moving_image = load_reference_volume(moving_path)
        if (container or {}).get("kind") == "fsl-sif":
            self._run_isolated(job, container, inputs, registration / "output", [
                "flirt", "-in", f"/input/{moving_path.name}", "-ref", f"/input/{fixed_path.name}",
                "-out", "/output/aligned.nii.gz", "-omat", "/output/transform.mat",
                "-dof", str(dof), "-cost", "normmi", "-interp", "trilinear",
            ])
            result = _write_volume(registration / "output/aligned.nii.gz", target)
            ras = _flirt_to_ras(np.loadtxt(registration / "output/transform.mat"), flirt_moving_image, fixed_image)
        elif self._is_unified(container):
            self._run_isolated(job, container, inputs, registration / "output", [
                "register", "--moving", f"/input/{moving_path.name}", "--fixed", f"/input/{fixed_path.name}",
                "--matrix", "/output/moving_to_fixed_ras.txt", "--dof", str(dof), "--threads", str(self.threads),
            ])
            ras = affine_ok(np.loadtxt(registration / "output/moving_to_fixed_ras.txt"))
            result = _warp_volume(moving_path, fixed_image, ras, target, mask=False)
        else:
            remote = [self.runner.mapped_path(container, path) for path in (moving_path, fixed_path, output, matrix)]
            arguments = ["flirt", "-in", remote[0], "-ref", remote[1], "-out", remote[2],
                         "-omat", remote[3], "-dof", str(dof), "-cost", "normmi", "-interp", "trilinear"]
            self._run(job, self.runner.fsl_command(container, scratch, arguments), docker=True)
            result = _write_volume(output, target)
            ras = _flirt_to_ras(np.loadtxt(matrix), flirt_moving_image, fixed_image)
        if not same_grid(result, fixed_image):
            raise ValueError(f"{key} 配准结果未对齐参考网格。")
        transforms = package / "transforms"
        transforms.mkdir(exist_ok=True)
        scaled_transform = transforms / f"{key}_flirt_scaled_voxel_mm.mat"
        if reduce_moving or self._is_unified(container):
            # Publish the equivalent transform in the original moving volume's voxel-mm basis.
            original_matrix = (_scaled_mm(fixed_image) @ np.linalg.inv(fixed_image.affine) @ ras
                               @ moving_image.affine @ np.linalg.inv(_scaled_mm(moving_image)))
            np.savetxt(scaled_transform, original_matrix, fmt="%.12g")
        else:
            shutil.copyfile(matrix, scaled_transform)
        np.savetxt(transforms / f"{key}_scanner_ras.txt", ras, fmt="%.12g")
        return ras

    def _mni(self, job, container, scratch, package, reference_path, vascular_method, *,
             export_surfaces=False, saved_affine=None):
        template_path = self.mni_template
        if not path_exists("mni_template", template_path):
            raise ValueError(MNI_TEMPLATE_REQUIRED)
        mni = package / "mni_1mm"
        mni.mkdir()
        target = mni / reference_path.name
        if saved_affine is not None:
            template = load_reference_volume(template_path)
            ras = _warp_with_saved_affine(reference_path, target, template, saved_affine, package, "native_to_mni")
        else:
            ras = self._flirt(job, container, scratch, reference_path, template_path, target, package, "native_to_mni", dof=12)
        reference = load_reference_volume(target)
        for native in reference_path.parent.glob("*.nii.gz"):
            if native == reference_path:
                continue
            self._check()
            is_label = native.name.endswith(("_mask.nii.gz", "_labels.nii.gz"))
            _warp_volume(native, reference, ras, mni / native.name, mask=is_label)
        MaskVolume.read(mni / "brain_mask.nii.gz", "MNI 脑掩膜", reference=reference)
        if export_surfaces:
            surfaces = mni / "surfaces"
            surfaces.mkdir()
            for directory in (reference_path.parent / "surfaces", package / "envelope"):
                for source in directory.glob("*.vtp"):
                    self._check()
                    mesh = load_world_mesh(source, "scanner-ras")
                    mesh.transform(ras, inplace=True)
                    mesh.save(surfaces / source.name)
        methods = [vascular_method] if isinstance(vascular_method, str) else vascular_method or []
        for method in methods:
            directory = package / "vascular"
            native = directory / "native_space" / method
            standard = directory / "mni_1mm" / method
            standard.mkdir(parents=True)
            for filename, is_mask in (("mask.nii.gz", True), ("vesselness.nii.gz", False),
                                      ("search-roi.nii.gz", True), ("excluded-regions.nii.gz", True)):
                self._check()
                if (native / filename).is_file():
                    _warp_volume(native / filename, reference, ras, standard / filename, mask=is_mask)
            MaskVolume.read(standard / "mask.nii.gz", "MNI 血管掩膜", reference=reference)
            mesh = load_world_mesh(native / "surface.vtp", "scanner-ras")
            mesh.transform(ras, inplace=True).save(standard / "surface.vtp")
        transforms = package / "transforms"
        np.savetxt(transforms / "mni_to_native_scanner_ras.txt", np.linalg.inv(ras), fmt="%.12g")
        atomic_json(transforms / "manifest.json", {"reference": reference_path.relative_to(package).as_posix(),
                    "mni_reference": target.relative_to(package).as_posix(), "native_to_mni": "native_to_mni_scanner_ras.txt",
                    "mni_to_native": "mni_to_native_scanner_ras.txt", "units": "mm",
                    "template": MNI_TEMPLATE, "template_sha256": file_hash(template_path),
                    "method": "M2FTrans ANTs affine" if saved_affine is not None else
                    f"{(container or {}).get('algorithm') or 'FSL FLIRT'} affine"})

    def _vascular(self, job, config, package, reference_path, brain, tumor, manifest):
        methods = config.get("vascular_methods") or [config["vascular_method"]]
        vascular = package / "vascular"
        native = vascular / "native_space"
        t1ce = reference_path.parent / "t1ce.nii.gz"
        resolver = self._resolver()
        choices, reason = resolver.resolve("vascular", [])
        if reason.startswith("ECOLOC_PROVIDER_") or (hasattr(self.runner, "unified_provider") and not choices):
            raise ValueError(f"血管提取不可用。{reason}")
        legacy_image = None
        results, used = {}, {}
        for index, method in enumerate(methods, 1):
            self._check()
            self._store.update(job, log=f"血管提取 ({index}/{len(methods)})：{method}")
            provider = choices.get(method)
            if self._is_unified(provider):
                worker = provider
                used[method] = provider_info(provider)
            else:
                if choices and (provider is None or not provider["available"]):
                    raise ValueError(f"血管算法 {method} 不可用。{reason}")
                legacy_image = legacy_image or (provider or {}).get("image_id") or self.runner.vascular_image_id()
                worker = legacy_image
                used[method] = {"kind": "legacy-image", "image": VASCULAR_IMAGE, "image_id": legacy_image,
                                "device": "cuda" if method == "vesselfm" else "cpu"}
            results[method] = self._run_vascular_method(job, worker, method, t1ce, brain, tumor, native / method)
        selected = "vesselfm" if "vesselfm" in results else methods[0]
        atomic_json(vascular / "manifest.json", {"selected_method": selected, "methods": results})
        directory = native / selected
        manifest["vascular"] = (directory / "mask.nii.gz").relative_to(package).as_posix()
        manifest["vascular_volume"] = (directory / "vesselness.nii.gz").relative_to(package).as_posix()
        return used

    def _run_vascular_method(self, job, image_id, method, t1ce, brain, tumor, directory):
        directory.mkdir(parents=True)
        if isinstance(image_id, dict):
            provider = image_id
            with TemporaryDirectory(prefix="vascular-input-", dir=directory.parent) as staging:
                inputs = Path(staging)
                shutil.copyfile(t1ce, inputs / "t1ce.nii.gz")
                shutil.copyfile(brain, inputs / "brain.nii.gz")
                args = ["vesselfm" if method == "vesselfm" else "vascular", "--method", method,
                        "--t1ce", "/input/t1ce.nii.gz", "--brain", "/input/brain.nii.gz",
                        "--output", "/output", "--threads", str(self.threads)]
                if tumor is not None:
                    shutil.copyfile(tumor, inputs / "tumor.nii.gz")
                    args.extend(["--tumor", "/input/tumor.nii.gz"])
                self._run_isolated(job, provider, inputs, directory, args)
        else:
            provider = {"kind": "legacy-image", "image": VASCULAR_IMAGE, "image_id": image_id,
                        "device": "cuda" if method == "vesselfm" else "cpu"}
            name = f"ecoloc-vascular-{uuid4().hex}"
            command = self.runner.vascular_command(image_id, name, method, t1ce, brain, tumor, directory, self.threads)
            try:
                self._run(job, command, docker=True)
            except BaseException:
                with suppress(ValueError, OSError):
                    self.runner.remove_vascular_job(name)
                raise
        self._check()
        mask, vesselness = (directory / filename for filename in ("mask.nii.gz", "vesselness.nii.gz"))
        if not mask.is_file() or not vesselness.is_file():
            raise ValueError("血管容器未输出掩膜和血管响应。")
        reference = load_reference_volume(t1ce)
        native_mask = MaskVolume.read(mask, "血管掩膜", reference=reference)
        response = load_reference_volume(vesselness)
        if not same_grid(response, reference):
            raise ValueError("血管响应与定稿 T1ce 网格不同。")
        surface = directory / "surface.vtp"
        generated = not surface.is_file()
        if generated:
            native_mask.surface().save(surface)
        provenance_path = directory / "provenance.json"
        if provenance_path.is_file():
            details = json.loads(provenance_path.read_text(encoding="utf-8"))
            if not isinstance(details, dict) or details.get("algorithm") != method:
                raise ValueError("血管容器输出的算法与任务不一致。")
        else:
            details = {"algorithm": method, "input_sha256": file_hash(t1ce)}
        atomic_json(provenance_path, {**details, "image": provider["image"], "image_id": provider["image_id"],
                                     "provider": provider_info(provider), "threads": self.threads,
                                     "surface_source": "host_mask" if generated else "worker"})
        return {"default_threshold": details["default_threshold"]} if "default_threshold" in details else {}
