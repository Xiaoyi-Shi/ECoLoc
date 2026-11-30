"""Process supervision shared by the ECoLoc worker entry points."""

import os
from pathlib import Path
import signal
import subprocess
import sys
from threading import Thread


def run(dispatch):
    arguments = sys.argv[1:] or ["capabilities"]
    if arguments[0] != "--controlled":
        dispatch(arguments)
        return
    if os.read(0, 1) != b"1":
        raise SystemExit(130)
    with subprocess.Popen(
        [sys.executable, str(Path(sys.argv[0]).resolve()), *arguments[1:]],
        stdin=subprocess.DEVNULL, start_new_session=True,
    ) as child:
        def watch():
            while os.read(0, 1024):
                pass
            if child.poll() is None:
                try:
                    os.killpg(child.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass

        Thread(target=watch, daemon=True).start()
        status = child.wait()
    raise SystemExit(status if status >= 0 else 128 - status)
