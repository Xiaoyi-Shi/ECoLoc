"""Write local photo and volume copies with fresh metadata."""

import argparse
from pathlib import Path

import nibabel as nib
import numpy as np

from .case import Photo
from .imaging import affine_ok


def strip_asset(source: Path, target: Path):
    if target.exists() or source.resolve() == target.resolve():
        raise ValueError("请为清理后的副本指定新的文件")
    if target.suffix.lower() == ".png":
        with target.open("xb") as stream:
            stream.write(Photo.read(source, 1).png)
        return
    if not (target.name.lower().endswith(".nii.gz") or target.suffix.lower() == ".nii"):
        raise ValueError("目标文件须为 PNG 或 NIfTI")
    image = nib.load(source)
    values = np.asarray(image.dataobj)
    fresh = nib.Nifti1Image(values, affine_ok(image.affine), dtype=values.dtype)
    unit = image.header.get_xyzt_units()[0] if hasattr(image.header, "get_xyzt_units") else "mm"
    fresh.header.set_xyzt_units(xyz=unit)
    fresh.set_sform(image.affine, code="scanner")
    try:
        fresh.set_qform(image.affine, code="scanner", strip_shears=False)
    except nib.spatialimages.HeaderDataError:
        fresh.set_qform(None, code=0)
    nib.save(fresh, target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    strip_asset(args.source, args.target)


if __name__ == "__main__":
    main()
