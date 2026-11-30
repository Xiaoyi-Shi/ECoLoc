"""Resolve and persist local paths for preprocessing."""

from contextlib import suppress
import json
import os
from pathlib import Path
import zlib

import nibabel as nib
from nibabel.filebasedimages import ImageFileError

from .placement import atomic_json


ENV_FIELDS = {
    "freesurfer_sif": "ECOLOC_FREESURFER_SIF",
    "fs_license": "FS_LICENSE",
    "sif_freesurfer_home": "ECOLOC_SIF_FREESURFER_HOME",
    "fsl_sif": "ECOLOC_FSL_SIF",
    "models_dir": "ECOLOC_MODELS_DIR",
    "mni_template": "ECOLOC_MNI_TEMPLATE",
    "wsl_distro": "ECOLOC_WSL_DISTRO",
}
PATH_REQUIREMENTS = {
    "freesurfer_sif": "必须是现有的 .simg 或 .sif 文件",
    "fs_license": "必须是现有的非空 FreeSurfer 许可证文件",
    "fsl_sif": "必须是现有的 .simg 或 .sif 文件",
    "models_dir": "必须是现有的目录",
    "mni_template": "必须是现有且可读取的 NIfTI 文件（.nii 或 .nii.gz）",
}
DEFAULT_MODELS_DIR = Path(__file__).resolve().parents[2] / "ecoloc-models"
DEFAULT_FS_HOME = "/opt/freesurfer-8.2.0"
MNI_TEMPLATE = "tpl-MNI152NLin2009cAsym_res-01_T1w.nii.gz"
SIF_SUFFIXES = {".sif", ".simg"}


def config_path(root):
    override = os.getenv("ECOLOC_RUNTIME_CONFIG", "").strip()
    if override:
        return Path(override).expanduser().absolute()
    directory = root.parent if root.parent.name == ".ecoloc" else root / ".pipeline"
    return directory / "runtime.json"


def path_exists(field, value):
    if not value:
        return False
    with suppress(OSError, RuntimeError, ValueError):
        path = Path(value).expanduser()
        if field == "models_dir":
            return path.is_dir()
        if field == "fs_license":
            return path.is_file() and path.stat().st_size > 0
        if field == "mni_template":
            if not path.name.lower().endswith((".nii", ".nii.gz")) or not path.is_file():
                return False
            with suppress(EOFError, ImageFileError, zlib.error):
                return isinstance(nib.load(path), (nib.Nifti1Image, nib.Nifti2Image))
            return False
        return path.suffix.lower() in SIF_SUFFIXES and path.is_file()
    return False


def _normalize_fields(payload):
    if not isinstance(payload, dict):
        raise ValueError("运行环境配置必须是 JSON 对象。")
    values = {}
    for field, value in payload.items():
        if field not in ENV_FIELDS:
            raise ValueError(f"未知的运行环境配置字段：{field}。")
        if value is not None and not isinstance(value, str):
            raise ValueError(f"{field} 必须是字符串或 null。")
        values[field] = (value or "").strip()
    return values


def _read_saved(path):
    if path is None:
        return {}
    try:
        return _normalize_fields(json.loads(path.read_text(encoding="utf-8-sig")))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as exc:
        raise ValueError(f"无法读取运行环境配置 {path}：{exc}") from exc


def _discover_sif(directory):
    with suppress(OSError, RuntimeError, ValueError):
        images = [path for path in directory.iterdir() if path_exists("freesurfer_sif", path)]
        if len(images) == 1:
            return str(images[0])
    return ""


class RuntimeConfig:
    def __init__(self, path=None, *, models=None):
        self.path = path
        self.saved = _read_saved(path)
        self.effective = {}
        for field, variable in ENV_FIELDS.items():
            if value := os.getenv(variable, "").strip():
                self.effective[field] = {"value": value, "source": "env"}
            elif value := self.saved.get(field):
                self.effective[field] = {"value": value, "source": "config"}
            else:
                self.effective[field] = {"value": "", "source": "unset"}

        model_fallback = str(Path(models).expanduser().resolve() if models is not None else DEFAULT_MODELS_DIR)
        if models is not None or path_exists("models_dir", model_fallback):
            self._fallback("models_dir", model_fallback, "default" if models is not None else "convention")
        self.models_dir = self.value("models_dir") or model_fallback

        with suppress(OSError, RuntimeError, ValueError):
            models_dir = Path(self.models_dir).expanduser().absolute()
            fs_dir = models_dir / "freesurfer"
            if not self.value("freesurfer_sif"):
                self._fallback("freesurfer_sif", _discover_sif(fs_dir), "convention")
            self._discover_path("fs_license", fs_dir / "license.txt")
            self._discover_path("mni_template", models_dir / "templates" / MNI_TEMPLATE)
        if path is not None:
            self._discover_path("fs_license", path.parent / "license.txt")
            self._discover_path("mni_template", path.parent / "templates" / MNI_TEMPLATE)
        self._fallback("sif_freesurfer_home", DEFAULT_FS_HOME, "default")
        for field in PATH_REQUIREMENTS:
            self.effective[field]["exists"] = path_exists(field, self.value(field))

    def _fallback(self, field, value, source):
        if value and not self.value(field):
            self.effective[field] = {"value": value, "source": source}

    def _discover_path(self, field, path):
        if not self.value(field) and path_exists(field, path):
            self._fallback(field, str(path), "convention")

    def value(self, field):
        return self.effective[field]["value"]

    def report(self):
        return {"config_path": str(self.path), "saved": {field: self.saved.get(field, "") for field in ENV_FIELDS},
                "effective": self.effective}


def update_saved(path, payload):
    updates = _normalize_fields(payload)
    for field, value in updates.items():
        if not value:
            continue
        if field in PATH_REQUIREMENTS and not path_exists(field, value):
            raise ValueError(f"{field} {PATH_REQUIREMENTS[field]}：{value}。")
        if field == "sif_freesurfer_home" and not value.startswith("/"):
            raise ValueError("sif_freesurfer_home 必须以 / 开头。")
    saved = _read_saved(path) | updates
    saved = {field: value for field, value in saved.items() if value}
    atomic_json(path, saved)
