"""Offline, SHA-256-pinned artifacts for the ECoLoc container workers."""

import argparse
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
from shutil import copyfile, copyfileobj
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile


@dataclass(frozen=True)
class Model:
    id: str
    version: str
    source: str
    license: str
    terms: str
    env: str
    files: dict[str, str]
    archive_sha256: str | None = None

    @property
    def directory(self):
        return PurePosixPath(self.id, self.version)

    @property
    def container_path(self):
        path = PurePosixPath("/models") / self.directory
        return str(path / next(iter(self.files)) if len(self.files) == 1 else path)


BET_FOLDS = {f"{i}.model": digest for i, digest in enumerate((
    "6f75233753c4750672815e2b7a86db754995ae44b8f1cd77bccfc37becd2d83c",
    "5fcd430c271bb5e13ea8d44f3d303b2dfafa4d0845c1aec6c5a7375f6d727189",
    "558ede4acb35537585219ece9c6b4b627dd3c019c6865daed0dfc80781dd94e9",
    "57bf67a58c9e925b13d5b9ae6d6bb648deaf759f6d0af2ccad67651d7a2a93db",
    "567689e4dff87debe357b30e4414c412485207657d1e99c33bf0bf587d28bf32",
))}
BET_SOURCE = "https://zenodo.org/records/2540695"
BET_TERMS = "Attribute the checkpoint authors under the upstream Zenodo terms."
MODELS = {model.id: model for model in (
    Model("m2ftrans-brats2021", "v1-80", "https://github.com/Jun-Jie-Shi/M2FTrans",
          "Checkpoint redistribution terms unstated", "The source MIT license does not grant checkpoint rights.",
          "ECOLOC_M2FTRANS_CHECKPOINT", {"m2ftransv1_brats2021_80.pth":
              "1349a99ba0f98366c0f7df5ff2e80f0149bd889a8e2c7e045b59ae68664d90f9"}),
    Model("brainles-hd-bet", "0.0.11", BET_SOURCE, "CC BY 4.0", BET_TERMS, "ECOLOC_BRAINLES_BET", BET_FOLDS),
    Model("brainles-atlas", "2.0.0", "https://zenodo.org/records/15927391",
          "CC BY 4.0 (Zenodo record)", "Check SRI24, BraTS, and ICBM attribution and underlying terms.",
          "ECOLOC_BRAINLES_ATLAS", {
              "brats_MNI152lin_T1_1mm.nii.gz": "bcd5833e172b6554ec60ca80a5aaa3bf53faefe3511eea21b9312790355e1fe5",
              "brats_sri24.nii": "50ceb5c1f1b727bf578110bea92d80ed801cf6d3207e08b619db548a27023b1b",
              "brats_sri24_skullstripped.nii": "411d00a3bad7dbce3dcd133b7b41e1c4da80476c8bc98256b0b756a98d05f100",
              "mni_icbm152_t1_tal_nlin_sym_09c.nii": "93359ab97c1c027376397612a9b6c30e95406c15bf8695bd4a8efcb2064eaa34",
              "sri24.nii": "1e43bd8cc81407f4989ded7cf735afb8c83d8259a55fca543b40215b9f6c9f3d",
              "sri24_skullstripped.nii": "b6a90a8896eb66fc05e9819a8a6554e8c8a788568b0c949603a2cc0f8722417c",
          }),
    Model("mic-dkfz-hd-bet", "1.5.0", "https://zenodo.org/records/14445620",
          "CC BY 4.0", BET_TERMS, "ECOLOC_HDBET15", {
              "dataset.json": "aad907d0ec0abbd49da7eabacf640a768efd83e8e96e8b60322a2739b7de766a",
              "dataset_fingerprint.json": "4c94453a38206fe773cfb0a0223dbab39a495ae3bb9b8c485784ec86650825d7",
              "plans.json": "c4994d570255573277d57dfd2789a4c5c25dfe6c4c050625f1d186adbbcf8811",
              "fold_all/checkpoint_final.pth": "d31dc59b4c5fe0028070901870c44c0b526f48c507ce50804941344356df7b52",
          }, archive_sha256="125c40e2a19acd8827a42a0e922c6140ed5518e20ff7ccfadc0ebdf32e17dfc8"),
    Model("vesselfm", "all-dd70bbd", "https://huggingface.co/bwittmann/vesselFM/tree/dd70bbdd2b9de06b1316b4d1105bda9766c24fd7",
          "Open RAIL++-M", "Research and non-commercial use only, subject to underlying dataset terms.",
          "ECOLOC_VESSELFM_CHECKPOINT",
          {"vesselFM_all.pt": "8a6f1e0939e76cd0737c344d2ad3f56767c67cafa8bd3a5faef129d4879733c6"}),
    Model("supersynth", "august-2025", "https://www.freesurfer.net/fswiki/SuperSynth",
          "FreeSurfer and model terms", "Obtain the checkpoint from the maintainer and use under its terms.",
          "ECOLOC_SUPERSYNTH_CHECKPOINT",
          {"SuperSynth_August_2025.pth": "7f75926757070f53e1e43c4bf31dafe2e599ef56438ce60347f12e9133bffd1d"}),
)}
REQUIREMENTS = {
    "tumor_m2ftrans": ("m2ftrans-brats2021", "brainles-hd-bet", "brainles-atlas"),
    "vesselfm": ("vesselfm",),
    "supersynth": ("supersynth",),
    "hd_bet_1_5": ("mic-dkfz-hd-bet",),
}


def models_root(root=None):
    return Path(root or os.environ.get("ECOLOC_MODELS_DIR") or "ecoloc-models").expanduser().resolve()


@lru_cache(maxsize=128)
def _cached_digest(path, signature):
    return _digest(path, signature)


def _digest(path, signature):
    with path.open("rb") as stream:
        sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
    if _signature(path) != signature:
        raise ValueError(f"Model file changed during verification: {path}")
    return sha256


def _signature(path):
    info = path.stat()
    return info.st_size, info.st_mtime_ns, info.st_ctime_ns, info.st_ino


def disk_sha256(path, *, cached=False):
    path = Path(path)
    digest = _cached_digest if cached else _digest
    return digest(path, _signature(path))


def _check_file(path, expected, *, cached=False):
    if not path.is_file():
        raise ValueError(f"Missing model file: {path}")
    if disk_sha256(path, cached=cached) != expected:
        raise ValueError(f"SHA-256 mismatch: {path} (expected {expected})")


class ModelRegistry:
    def __init__(self, root=None):
        self.root = models_root(root)

    def _directory(self, model):
        directory = self.root.joinpath(*model.directory.parts)
        if directory.resolve() != directory:
            raise ValueError(f"Model directory must not be a symlink: {directory}")
        return directory

    def verify(self, model_id, *, cached=False):
        model = MODELS[model_id]
        directory = self._directory(model)
        for name, digest in model.files.items():
            path = directory / name
            if path.resolve() != path:
                raise ValueError(f"Model artifact must not be a symlink: {path}")
            _check_file(path, digest, cached=cached)
        return dict(model.files)

    def status(self, model_ids=None):
        reports = []
        for model_id in MODELS if model_ids is None else model_ids:
            model = MODELS[model_id]
            try:
                self.verify(model_id)
                reason = ""
            except (OSError, ValueError) as exc:
                reason = str(exc)
            reports.append({**asdict(model), "container_path": model.container_path,
                            "ready": not reason, "reason": reason})
        return reports

    def bindings(self, capability):
        """Return verified container environment paths and artifact hashes."""
        env, hashes = {}, {}
        for model_id in REQUIREMENTS.get(capability, ()):
            model = MODELS[model_id]
            hashes[model_id] = self.verify(model_id, cached=True)
            env[model.env] = model.container_path
        return env, hashes

    def import_model(self, model_id, source):
        model = MODELS[model_id]
        source = Path(source).expanduser().resolve(strict=True)
        zipped = bool(model.archive_sha256 and source.is_file() and source.suffix.lower() == ".zip")
        if source.is_file() and len(model.files) != 1 and not zipped:
            raise ValueError(f"Import {model_id} from a directory containing its registered files or official archive.")
        directory = self._directory(model)
        directory.parent.mkdir(parents=True, exist_ok=True)
        with ExitStack() as cleanup:
            temporary = cleanup.enter_context(TemporaryDirectory(prefix=".import-", dir=directory.parent))
            staging = Path(temporary) / "verified"
            archive = None
            if zipped:
                _check_file(source, model.archive_sha256)
                archive = cleanup.enter_context(ZipFile(source))
            for name, digest in model.files.items():
                target = staging / name
                target.parent.mkdir(parents=True, exist_ok=True)
                if archive:
                    with archive.open(name) as original, target.open("wb") as output:
                        copyfileobj(original, output, length=1024**2)
                else:
                    copyfile(source / name if source.is_dir() else source, target)
                _check_file(target, digest)
            try:
                staging.rename(directory)
            except OSError:
                if not directory.is_dir() or self._directory(model) != directory:
                    raise
            else:
                return self.verify(model_id)
            for name in model.files:
                target = directory / name
                if target.parent.resolve() != target.parent:
                    raise ValueError(f"Model directory must not be a symlink: {target.parent}")
                target.parent.mkdir(parents=True, exist_ok=True)
                (staging / name).replace(target)
        return self.verify(model_id)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, help="Model cache directory (overrides ECOLOC_MODELS_DIR)")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("status", "verify"):
        command = commands.add_parser(name)
        selection = command.add_mutually_exclusive_group()
        selection.add_argument("--model", choices=MODELS)
        selection.add_argument("--capability", choices=REQUIREMENTS)
    command = commands.add_parser("import")
    command.add_argument("model", choices=MODELS)
    command.add_argument("source", type=Path)
    args = parser.parse_args(argv)
    registry = ModelRegistry(args.root)
    if args.command == "import":
        try:
            registry.import_model(args.model, args.source)
        except (OSError, ValueError, BadZipFile, KeyError) as exc:
            parser.error(str(exc))
    model_ids = [args.model] if args.model else REQUIREMENTS.get(getattr(args, "capability", None))
    status = registry.status(model_ids)
    print(json.dumps(status, indent=2))
    return int(args.command == "verify" and any(not model["ready"] for model in status))


if __name__ == "__main__":
    raise SystemExit(main())
