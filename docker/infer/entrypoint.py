"""ECoLoc GPU worker CLI with explicit offline artifact paths."""

import json
import os
from pathlib import Path
import sys

from entry import run
from model_registry import MODELS
from vascular import main as vascular


DEFAULTS = {model.env: model.container_path for model in MODELS.values()}
VESSEL = {"vesselfm": "vesselFM"}
WORKER_ROOT = Path(__file__).resolve().parent


def configure_models(*names):
    for name in names:
        path = Path(os.environ.get(name, DEFAULTS[name])).resolve()
        if not path.is_relative_to("/models") or not path.exists():
            raise ValueError(f"{name} must point to an imported offline artifact under /models: {path}")
        os.environ[name] = str(path)


def dispatch(argv):
    command, *args = argv
    if command == "capabilities":
        print(json.dumps({"contract_version": 1, "capabilities": ["tumor_m2ftrans", "eclare", "vascular"],
                          "vascular_methods": VESSEL}))
    elif command == "probe-cuda":
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable in ecoloc-infer.")
        print(torch.cuda.get_device_name(0))
    elif command == "m2ftrans":
        configure_models("ECOLOC_M2FTRANS_CHECKPOINT", "ECOLOC_BRAINLES_BET", "ECOLOC_BRAINLES_ATLAS")
        os.execv(sys.executable, [sys.executable, str(WORKER_ROOT / "m2ftrans.py"), *args,
                                  "--checkpoint", os.environ["ECOLOC_M2FTRANS_CHECKPOINT"]])
    elif command == "vesselfm":
        configure_models("ECOLOC_VESSELFM_CHECKPOINT")
        vascular(args, methods=VESSEL)
    elif command == "eclare":
        os.execv("/opt/eclare/bin/run-eclare", ["run-eclare", *args])
    else:
        raise SystemExit(f"Unknown inference worker command: {command}")


if __name__ == "__main__":
    run(dispatch)
