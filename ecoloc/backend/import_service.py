"""Validate local import assets and manage saved case manifests."""

from contextlib import suppress
from datetime import datetime
import json
import os
from pathlib import Path, PureWindowsPath
import re
import shutil
from tempfile import TemporaryDirectory

from nibabel.filebasedimages import ImageFileError

from .case import _case_manifest_lock, case_asset_path, load_reference_volume
from .imaging import MaskVolume
from .placement import atomic_json
from .vascular_3d import VascularVolume3D
from .ventricles import NATIVE_VENTRICLES_MASK


VOLUME_SUFFIXES = (".nii.gz", ".nii", ".mgz", ".mgh")
CASE_ID = re.compile(r"[0-9a-f]{12}")
REQUIRED_WEIGHT_FILES = ("plans.json", "dataset.json", "fold_all/checkpoint_final.pth")


def validate_volumes(t1, tumor, vascular=None):
    try:
        reference = load_reference_volume(t1)
        if tumor is not None:
            MaskVolume.read(tumor, "肿瘤掩膜", reference=reference)
    except (ImageFileError, OSError, EOFError) as exc:
        raise ValueError("无法读取 T1 或肿瘤掩膜。请检查文件格式和完整性。") from exc
    if vascular is not None:
        try:
            VascularVolume3D.read(vascular, "血管影像", reference=reference)
        except (ImageFileError, OSError, EOFError) as exc:
            raise ValueError("无法读取血管影像。请检查文件格式和完整性。") from exc


def check_hd_bet_weights(weights):
    weights = Path(weights)
    if not all((weights / relative).is_file() for relative in REQUIRED_WEIGHT_FILES):
        raise ValueError("缺少本地 HD-BET 权重。请按 README 准备权重后重试。")


def sanitize_case_label(raw):
    return " ".join(raw.split())[:40]


def match_volume_suffix(filename):
    name = (filename or "").lower()
    return next((suffix for suffix in VOLUME_SUFFIXES if name.endswith(suffix)), None)


def build_imported_manifest(t1_name, tumor_name=None, label="", vascular_name=None):
    manifest = {
        "reference": t1_name,
        "surfaces": [{"path": "envelope/hd-bet-envelope.vtp", "frame": "scanner-ras", "pial": False}],
        "stage": "待放置电极",
    }
    if label:
        manifest["label"] = label
    if tumor_name is not None:
        manifest["tumor"] = tumor_name
    if vascular_name is not None:
        manifest["vascular_volume"] = vascular_name
    return manifest


def write_case_manifest(stage_dir, manifest):
    atomic_json(Path(stage_dir) / "case.json", manifest)


def list_saved_case_manifests(root):
    manifests = (path for path in Path(root).glob("*/case.json")
                 if CASE_ID.fullmatch(path.parent.name) and path.is_file())
    return sorted(manifests, key=lambda path: path.stat().st_mtime, reverse=True)


def read_case_metadata(manifest_path):
    path = Path(manifest_path)
    case_id = path.parent.name
    label = ""
    has_tumor = False
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            label = str(data.get("label") or "").strip()
            has_tumor = "tumor" in data
    except (OSError, ValueError):
        pass
    mtime = datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
    return case_id, label, has_tumor, mtime


def case_has_vascular(manifest_path) -> bool:
    try:
        data = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(data, dict) and "vascular_volume" in data


def case_has_ventricles(manifest_path: Path) -> bool:
    path = Path(manifest_path)
    if (path.parent / NATIVE_VENTRICLES_MASK).is_file():
        return True
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(data, dict) and ("ventricles" in data or "ventricles_surface" in data)


def _protected_case_assets(case_dir, manifest):
    def paths(value):
        if isinstance(value, str):
            with suppress(ValueError):
                yield case_asset_path(case_dir, value)
        elif isinstance(value, list):
            for item in value:
                yield from paths(item)
        elif isinstance(value, dict):
            for item in value.values():
                yield from paths(item)

    keys = (
        "reference", "freesurfer_reference", "electrodes", "tumor", "vascular", "brain",
        "photos", "surfaces", "tumor_surface", "vascular_surface", "ventricles", "ventricles_surface", "spaces", "modalities",
        "overlays", "vascular_methods", "transforms",
    )
    protected = {path for key in keys for path in paths(manifest.get(key))}
    # Directory-discovered variants remain assets after a legacy volume upload.
    for directory in ("vascular", "native_space", "mni_1mm"):
        path = case_asset_path(case_dir, directory)
        if path.is_dir():
            protected.add(path)
            protected.update(item.resolve() for item in path.rglob("*") if item.is_file())
    return protected


def attach_vascular_to_case(case_dir, staged_vascular, target_filename) -> None:
    """Publish the validated volume and replace the case manifest atomically."""
    case_dir = Path(case_dir).resolve()
    staged = Path(staged_vascular)
    filename = PureWindowsPath(target_filename)
    if filename.name != str(target_filename) or filename.is_reserved() or not match_volume_suffix(filename.name):
        raise ValueError("血管影像目标须为病例目录内的影像文件名。")
    target = case_dir / filename.name
    manifest_path = case_dir / "case.json"

    with _case_manifest_lock:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict) or not isinstance(manifest.get("reference"), str):
            raise ValueError("病例清单缺少参考影像。")
        old_name = manifest.get("vascular_volume")
        old_path = case_dir / old_name if isinstance(old_name, str) else None
        old = old_path.resolve() if old_path is not None else None
        protected = _protected_case_assets(case_dir, manifest)
        if (target.is_symlink() or target.resolve() in protected
                or (target.exists() and (target != old or not target.is_file()))):
            raise ValueError("血管影像目标已被其他病例文件占用。")
        staged_asset = staged.resolve()
        if staged_asset == target or staged_asset == old or staged_asset in protected:
            raise ValueError("血管影像须从独立的暂存文件导入。")

        with TemporaryDirectory(prefix=".vascular-", dir=case_dir) as temporary:
            candidate = Path(temporary) / filename.name
            shutil.copyfile(staged, candidate)
            validate_volumes(case_asset_path(case_dir, manifest["reference"]), None, candidate)
            backup = None
            if target.is_file():
                backup = Path(temporary) / "previous"
                shutil.copyfile(target, backup)
            os.replace(candidate, target)
            try:
                updated = {**manifest, "vascular_volume": filename.name}
                if case_asset_path(case_dir, "vascular/manifest.json").is_file():
                    updated["vascular_volume_override"] = True
                write_case_manifest(case_dir, updated)
            except BaseException:
                if backup is None:
                    target.unlink()
                else:
                    os.replace(backup, target)
                raise

        if old is not None and old != target and old.is_relative_to(case_dir) and old not in protected:
            with suppress(OSError):
                old_path.unlink(missing_ok=True)
        with suppress(OSError):
            staged.unlink(missing_ok=True)


def read_log_tail(path, max_lines=6):
    if not path:
        return ""
    path = Path(path)
    if not path.is_file():
        return ""
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(line for line in lines[-max_lines:] if line.strip())


def delete_case_directory(folder):
    shutil.rmtree(folder)


def extract_cli_args(t1, weights, out_dir, threads):
    return "ecoloc.backend.extract", ["--t1", t1, "--weights", weights, "--out", out_dir, "--threads", threads]
