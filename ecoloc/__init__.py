"""Local ECoG electrode localization and review."""

__version__ = "a1.0.0"

import os
from pathlib import Path
import sys


if os.name == "nt":
    _prefix = Path(sys.prefix)
    _dll_dirs = [str(p) for p in (_prefix, _prefix / "Library" / "bin", _prefix / "Scripts") if p.is_dir()]
    if _dll_dirs:
        _current_path = os.environ.get("PATH", "")
        _entries = _current_path.split(os.pathsep) if _current_path else []
        _missing = [d for d in _dll_dirs if d not in _entries]
        if _missing:
            os.environ["PATH"] = os.pathsep.join([*_missing, _current_path]) if _current_path else os.pathsep.join(_missing)
        for _d in _dll_dirs:
            try:
                os.add_dll_directory(_d)
            except OSError:
                pass
