"""Inspect local input volumes and conservatively convert classic DICOM MR series."""

import hashlib
import json
from math import isfinite
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from zipfile import BadZipFile

import nibabel as nib
from nibabel.filebasedimages import ImageFileError

from .dicom_worker import (
    DICOM_SCRIPT, PATIENT_DICOM_SCRIPT, PATIENT_OUTPUT_DIRECTORIES, _ordinary_files, dicom_program, thickness_hint,
)
from .imaging import affine_ok
from .import_service import match_volume_suffix


MASK_MODALITIES = {"brain_mask", "tumor_mask", "vascular_mask", "vascular_volume"}
SOURCE_KINDS = {"acquired", "synthetic", "unknown", "derived"}
DICOM_SOURCE_WARNING = "DICOM 盘点需本机 pydicom 或可用的 DICOM 盘点 provider。"
DICOM_SUFFIXES = {"", ".dcm", ".ima", ".dicom"}

def local_path(value):
    if not isinstance(value, (str, Path)) or not str(value).strip() or "\0" in str(value):
        raise ValueError("请输入有效的本机绝对路径。")
    text = str(value)
    path = Path(text)
    if text.startswith(("\\\\", "//")) or not path.is_absolute() or ":" in text[len(path.anchor):]:
        raise ValueError("请输入本机绝对路径。网络路径和设备路径不可用。")
    try:
        resolved = path.resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise ValueError(f"本机路径不存在或无法读取：{path}") from exc
    if str(resolved).startswith(("\\\\", "//")) or not (resolved.is_dir() or resolved.is_file()):
        raise ValueError("本机路径须指向普通文件或目录。")
    return resolved


def modality_hint(name):
    tokens = re.sub(r"[^a-z0-9]+", " ", name.lower()).split()
    words = set(tokens)
    compact = "/".join(tokens)
    if words & {"brainmask", "skullstrip", "skullstripped"} or {"brain", "mask"} <= words:
        return "brain_mask"
    if words & {"tumor", "tumour", "segmentation"} and words & {"mask", "whole", "binary"}:
        return "tumor_mask"
    if words & {"vessel", "vascular", "vessels"}:
        return "vascular_mask" if "mask" in words else "vascular_volume"
    if "flair" in words:
        return "flair"
    if words & {"t1ce", "t1c", "t1gd", "t1cpost", "t1post", "postcontrast", "mpragepost"} or any(
        marker in compact for marker in ("t1/ce", "t1/post", "t1w/post", "post/contrast", "t1/gd")
    ):
        return "t1ce"
    if words & {"t2", "t2w"}:
        return "t2"
    if words & {"t1", "t1w", "mprage", "spgr"}:
        return "t1"
    return None


def volume_item(path):
    suffix = match_volume_suffix(path.name)
    stem = path.name[:-len(suffix)]
    modality = modality_hint(stem)
    tokens = set(re.sub(r"[^a-z0-9]+", " ", stem.lower()).split())
    source_kind = "unknown"
    sidecar = path.with_name(f"{stem}.json")
    try:
        if sidecar.is_file() and not sidecar.is_symlink() and sidecar.stat().st_size < 1_000_000:
            metadata = json.loads(sidecar.read_text(encoding="utf-8"))
            if isinstance(metadata, dict):
                source_kind = str(metadata.get("source_kind") or metadata.get("SourceKind") or "unknown").lower()
        if source_kind == "unknown" and path.parent.name in {"native_space", "mni_1mm"}:
            qc = path.parent.parent / "qc" / "provenance.json"
            if qc.is_file() and qc.resolve().is_relative_to(path.parent.parent) and qc.stat().st_size < 1_000_000:
                metadata = json.loads(qc.read_text(encoding="utf-8"))
                if isinstance(metadata, dict) and isinstance(metadata.get("modalities"), dict):
                    details = metadata["modalities"].get(modality)
                    if isinstance(details, dict):
                        source_kind = details.get("kind", "unknown")
    except (OSError, ValueError):
        pass
    if tokens & {"synthetic", "synthesized", "synth", "supersynth", "syn"}:
        source_kind = "synthetic"
    elif modality in MASK_MODALITIES:
        source_kind = "derived"
    elif not isinstance(source_kind, str) or source_kind not in SOURCE_KINDS:
        source_kind = "unknown"
    item = {"id": "volume-" + hashlib.sha256(str(path).encode()).hexdigest()[:24], "path": str(path),
            "label": path.name, "format": "nifti" if suffix.startswith(".nii") else "mgz",
            "modality": modality, "shape": None, "spacing": None, "source_kind": source_kind, "warnings": []}
    spacing_mm = None
    try:
        image = nib.load(path)
        affine_ok(image.affine)
        item["shape"] = list(image.shape)
        item["spacing"] = [float(value) for value in image.header.get_zooms()[:3]]
        if len(image.shape) != 3:
            item["warnings"].append("此影像为非三维体积。")
        units = getattr(image.header, "get_xyzt_units", lambda: ("mm", "unknown"))()[0]
        scale = {"meter": 1000., "micron": .001}.get(units, 1.)
        spacing_mm = [value * scale for value in item["spacing"]]
        if units != "mm":
            item["warnings"].append(f"NIfTI 空间单位为 {units}。")
        if source_kind == "unknown":
            item["warnings"].append("影像来源待确认。")
    except (ImageFileError, OSError, EOFError, ValueError) as exc:
        item["warnings"].append(f"无法读取有效影像：{exc}")
    item.update(thickness_hint(spacing_mm))
    return item


def patient_volume_files(path):
    for file in _ordinary_files(path, patient_only=True, input_only=False):
        if match_volume_suffix(file.name):
            yield file


def _dicom_candidate(path):
    return path.suffix.lower() in DICOM_SUFFIXES or _has_dicom_preamble(path)


def _has_dicom_preamble(path):
    with path.open("rb") as stream:
        return stream.read(132)[128:] == b"DICM"


def stage_dicom_source(source, staging, *, check=lambda: None):
    """Copy a bounded read-only import source to an existing shared Docker mount."""
    return _stage_dicom_source(source, staging, check=check)


def _stage_dicom_source(source, staging, *, check=lambda: None, patient_only=False):
    budget = 8 * 1024**3
    if source.is_file() and source.suffix.lower() == ".zip":
        if source.stat().st_size > budget:
            raise ValueError("工作区外的 DICOM ZIP 暂存上限为 8 GiB。")
        target = staging / "source.zip"
        _copy_with_check(source, target, check)
        return target
    target = staging / "source-dicom"
    target.mkdir()
    total = 0
    for index, file in enumerate(_ordinary_files(source, patient_only=patient_only)):
        check()
        if index >= 30_000:
            raise ValueError("DICOM 盘点来源超过 30000 个文件，请选择更小的目录。")
        if not _dicom_candidate(file):
            continue
        total += file.stat().st_size
        if total > budget:
            raise ValueError("工作区外的 DICOM 来源暂存上限为 8 GiB。")
        _copy_with_check(file, target / f"{index:06d}.dcm", check)
    return target


def _copy_with_check(source, target, check):
    with source.open("rb") as reader, target.open("xb") as writer:
        while chunk := reader.read(4 * 1024**2):
            check()
            writer.write(chunk)


def input_inventory(path, runner, containers=(), *, resolve_provider=None):
    return _input_inventory(path, runner, containers, resolve_provider=resolve_provider)


def patient_input_inventory(path, runner, containers, *, resolve_provider=None):
    return _input_inventory(path, runner, containers, patient_only=True, resolve_provider=resolve_provider)


def _input_inventory(path, runner, containers, *, patient_only=False, resolve_provider=None):
    items = []
    warnings = []
    files = _ordinary_files(path, patient_only=patient_only)
    may_have_dicom = False
    dicom_detected = False
    for count, file in enumerate(files):
        if count >= 30_000:
            warnings.append("文件盘点已达 30000 项上限。请选择更小的目录。")
            break
        if match_volume_suffix(file.name):
            items.append(volume_item(file))
        elif not may_have_dicom or (patient_only and not dicom_detected):
            try:
                candidate = (file == path and file.suffix.lower() == ".zip") or _dicom_candidate(file)
                may_have_dicom |= candidate
                if patient_only and candidate:
                    dicom_detected = bool(file.suffix) or _has_dicom_preamble(file)
            except OSError:
                pass
    if may_have_dicom or (not items and not patient_only):
        try:
            from importlib.util import find_spec

            provider = resolve_provider() if resolve_provider else None
            if provider and provider["kind"] != "legacy-container":
                dicom = runner.read_unified_dicom(provider, path, patient_only=patient_only)
            else:
                candidates = [provider] if provider else containers
                dicom = _legacy_inventory(path, runner, candidates, patient_only, may_have_dicom, find_spec)
            for item in dicom["items"]:
                item["path"] = str(path)
                item["modality"] = modality_hint(item["description"])
                words = set(re.sub(r"[^a-z0-9]+", " ", item["description"].lower()).split())
                if words & {"syn", "synthetic", "synth", "supersynth"}:
                    item["source_kind"] = "synthetic"
                items.append(item)
            warnings.extend(dicom["warnings"])
        except (OSError, ValueError, RuntimeError, BadZipFile) as exc:
            warnings.append(f"DICOM 盘点失败：{exc}")
    if not items:
        warnings.append("没有发现可读取的 NIfTI、MGZ 或 DICOM 序列。")
    report = {"items": sorted(items, key=lambda item: (item["label"], item["id"])), "warnings": warnings}
    if patient_only:
        report["has_dicom"] = dicom_detected or any(item["format"] == "dicom" for item in items)
    return report


def _legacy_inventory(path, runner, containers, patient_only, may_have_dicom, find_spec):
    compatible = [container for container in containers if container.get("dicom_available")]
    mapped = [(container, runner.mapped_path(container, path)) for container in compatible]
    remote = next(((container, mount) for container, mount in mapped if mount), None)
    if remote is not None:
        container, mount = remote
        script = PATIENT_DICOM_SCRIPT if patient_only else DICOM_SCRIPT
        dicom = runner.read_dicom(container, script, mount)
    elif find_spec("pydicom") is not None:
        dicom = dicom_program("patient_inventory" if patient_only else "inventory", path)
    else:
        container = next((item for item in compatible if runner.scratch_root(item) is not None), None)
        dicom = {"items": [], "warnings": [DICOM_SOURCE_WARNING]}
        if container is not None and may_have_dicom:
            with TemporaryDirectory(prefix=".ecoloc-inventory-", dir=runner.scratch_root(container)) as temporary:
                staged = _stage_dicom_source(path, Path(temporary), patient_only=patient_only)
                dicom = runner.read_dicom(container, DICOM_SCRIPT, runner.mapped_path(container, staged))
    return dicom
