"""ECoLoc CPU worker CLI."""

import argparse
import grp
import json
import os
from pathlib import Path
import pwd
import shutil
import subprocess
from tempfile import TemporaryDirectory

from dicom_worker import dicom_program
from entry import run
from vascular import RVX, main as vascular


def dicom(command, argv):
    parser = argparse.ArgumentParser(prog=command)
    parser.add_argument("--input", type=Path, default=Path("/input"))
    parser.add_argument("--output", type=Path, default=Path("/output"))
    if command == "dicom-convert":
        parser.add_argument("--series", required=True)
    args = parser.parse_args(argv)
    source = next((args.input / leaf for leaf in ("source.zip", "source-dicom")
                   if (args.input / leaf).exists()), args.input)
    if command == "dicom-inventory":
        report = dicom_program("inventory", source)
        (args.output / "inventory.json").write_text(json.dumps(report), encoding="utf-8")
        return
    with TemporaryDirectory(prefix="series-", dir=args.output) as temporary:
        dicom_program("stage", source, args.series, temporary)
        subprocess.run(["dcm2niix", "-g", "i", "-b", "y", "-ba", "y", "-z", "y", "-f", "volume",
                        "-o", args.output, temporary], check=True)
        shutil.copyfile(Path(temporary) / "series.sha256", args.output / "series.sha256")


def dispatch(argv):
    command, *args = argv
    if command == "capabilities":
        print(json.dumps({"contract_version": 1,
                          "capabilities": ["dicom_inventory", "dicom_convert", "register", "vascular", "sif_runtime"],
                          "vascular_methods": RVX}))
    elif command in ("dicom-inventory", "dicom-convert"):
        dicom(command, args)
    elif command == "vascular":
        vascular(args, methods=RVX)
    elif command == "register":
        from register import main

        main(args)
    elif command == "sif-exec":
        identity, *apptainer_args = args
        uid, gid = map(int, identity.split(":"))
        if uid != os.getuid() or gid != os.getgid():
            # Apptainer looks up the launch UID before creating its user namespace.
            try:
                grp.getgrgid(gid)
            except KeyError:
                with open("/etc/group", "a", encoding="utf-8") as groups:
                    groups.write(f"ecoloc-sif:x:{gid}:\n")
            try:
                pwd.getpwuid(uid)
            except KeyError:
                with open("/etc/passwd", "a", encoding="utf-8") as accounts:
                    accounts.write(f"ecoloc-sif:x:{uid}:{gid}:ECoLoc:/tmp:/usr/sbin/nologin\n")
            os.setgroups([])
            os.setgid(gid)
            os.setuid(uid)
        os.execvp("apptainer", ["apptainer", *apptainer_args])
    else:
        raise SystemExit(f"Unknown CPU worker command: {command}")


if __name__ == "__main__":
    run(dispatch)
