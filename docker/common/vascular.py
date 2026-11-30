"""Extract one registered vascular result for an ECoLoc case."""

import argparse
import hashlib
import json
from pathlib import Path


RVX = {
    "frangi": "Frangi", "jerman": "Jerman", "meijering": "Meijering", "oof": "OOF",
    "sato": "Sato", "zhang": "Zhang",
}
METHODS = {**RVX, "vesselfm": "vesselFM"}
BIN = Path("/opt/rvx/bin")
OUTWARD_MARGIN_MM = 5.


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(4 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def read_mask(path, reference, label):
    import nibabel as nib
    import numpy as np

    image = nib.load(path)
    if image.shape != reference.shape or not np.allclose(image.affine, reference.affine, rtol=0, atol=2e-4):
        raise ValueError(f"{label} does not match the T1ce grid.")
    values = np.asarray(image.dataobj)
    if not np.all(np.isin(values, (0, 1))):
        raise ValueError(f"{label} must be a binary mask.")
    return values.astype(bool)


def write_image(path, data, reference):
    import nibabel as nib

    image = nib.Nifti1Image(data, reference.affine)
    image.header.set_xyzt_units("mm")
    nib.save(image, path)


def rvx_response(args, image, values, search, roi, temporary):
    import os
    import subprocess

    import nibabel as nib
    import numpy as np

    response_path = temporary / "response.nii.gz"
    input_path, filter_grid = args.t1ce, image
    if args.method == "oof":
        # OOF's FFT buffers assume identity ITK direction.
        # Process the same voxel array with the same spacing on an axis-aligned
        # temporary grid, then write the response on the original grid.
        spacing = nib.affines.voxel_sizes(image.affine)
        local_affine = np.diag([-spacing[0], -spacing[1], spacing[2], 1.0])
        filter_grid = nib.Nifti1Image(values, local_affine)
        roi = temporary / "local_roi.nii.gz"
        write_image(roi, search.astype(np.uint8), filter_grid)
        input_path = temporary / "local_t1ce.nii.gz"
        write_image(input_path, values, filter_grid)
    command = [BIN / f"{RVX[args.method]}Vesselness", "--inputVolume", input_path, "--maskVolume", roi,
               "--outputVolume", response_path, "--sigmaMin", "0.6", "--sigmaMax", "2.0", "--nbSteps", "4"]
    settings = {"scales_mm": {"min": 0.6, "max": 2.0, "steps": 4}}
    subprocess.run(command, check=True, env={**os.environ, "ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS": str(args.threads)})
    response = nib.load(response_path)
    if response.shape != filter_grid.shape or not np.allclose(response.affine, filter_grid.affine, rtol=0, atol=2e-4):
        raise ValueError("The filter response does not match the input grid.")
    return np.asarray(response.dataobj, dtype=np.float32).copy(), settings


def seeded_vessels(response):
    import numpy as np
    from scipy.ndimage import label

    positive = response[response > 0]
    if positive.size == 0:
        raise ValueError("No positive vessel response in the search region.")
    low, high = np.percentile(positive, [90, 98])
    components, number = label((response >= low) & (response > 0), structure=np.ones((3, 3, 3)))
    seeded = np.bincount(components[(response >= high) & (response > 0)], minlength=number + 1) > 0
    kept = seeded & (np.bincount(components.ravel()) >= 3)
    kept[0] = False
    return kept[components], {
        "threshold_percentiles": [90, 98], "low_threshold": float(low), "high_threshold": float(high),
        "minimum_component_voxels": 3,
    }


def extract(args):
    from tempfile import TemporaryDirectory
    from time import perf_counter

    import nibabel as nib
    import numpy as np
    from scipy.ndimage import distance_transform_edt

    started = perf_counter()
    image = nib.load(args.t1ce)
    spacing = nib.affines.voxel_sizes(image.affine)
    values = np.asarray(image.dataobj, dtype=np.float32)
    if values.ndim != 3 or not np.isfinite(values).all() or values.min() == values.max():
        raise ValueError("T1ce must be a finite, non-constant three-dimensional volume.")
    if args.method == "vesselfm" and not np.allclose(spacing, spacing[0], rtol=1e-4):
        raise ValueError(f"{METHODS[args.method]} requires an isotropic registered T1ce grid.")
    brain = read_mask(args.brain, image, "Brain mask")
    search = brain.copy()
    excluded = np.zeros_like(brain)
    if args.method != "vesselfm":
        search &= distance_transform_edt(brain, sampling=spacing) <= 20
        if args.tumor is not None:
            excluded = read_mask(args.tumor, image, "Tumor mask")
            search &= ~excluded
    if not search.any():
        raise ValueError("The vascular search region is empty.")
    outside = ~brain & ~excluded & (
        distance_transform_edt(~brain, sampling=spacing) <= OUTWARD_MARGIN_MM + 1e-4
    )

    print(f"Extracting {METHODS[args.method]} on T1ce grid {image.shape}", flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    filenames = ("search-roi.nii.gz", "excluded-regions.nii.gz", "vesselness.nii.gz",
                 "mask.nii.gz", "provenance.json", "vesselness-outward.nii.gz")
    if any((args.output / name).exists() for name in filenames):
        raise FileExistsError("Select an empty result directory.")
    with TemporaryDirectory(prefix=".vascular-", dir=args.output) as temporary:
        staging = Path(temporary)
        roi = staging / filenames[0]
        write_image(roi, search.astype(np.uint8), image)
        write_image(staging / filenames[1], excluded.astype(np.uint8), image)
        if args.method == "vesselfm":
            from infer import predict

            response, settings = predict(values, args.threads, args.device)
        else:
            extraction_roi = search | outside
            expanded_roi = staging / "expanded-roi.nii.gz"
            write_image(expanded_roi, extraction_roi.astype(np.uint8), image)
            response, settings = rvx_response(args, image, values, extraction_roi, expanded_roi, staging)
        if not np.isfinite(response).all():
            raise ValueError("Vessel response contains nonfinite values.")
        write_image(staging / "vesselness-outward.nii.gz", np.where(outside, response, 0), image)
        response[~search] = 0
        if args.method == "vesselfm":
            mask = response > 0.5
            thresholds = {"default_threshold": 0.5}
        else:
            mask, thresholds = seeded_vessels(response)
        if not mask.any() or mask.all():
            raise ValueError("The filter and threshold did not produce a usable vascular mask.")
        write_image(staging / filenames[2], response, image)
        write_image(staging / filenames[3], mask.astype(np.uint8), image)
        provenance = {
            "algorithm": args.method, "input_sha256": file_sha256(args.t1ce),
            "clip_to_brain_inner_shell_mm": None if args.method == "vesselfm" else 20,
            "tumor_excluded": bool(excluded.any()), **settings, **thresholds,
            "outward_margin_mm": OUTWARD_MARGIN_MM, "outward_search_voxels": int(outside.sum()),
            "search_voxels": int(search.sum()), "vessel_voxels": int(mask.sum()),
            "seconds": round(perf_counter() - started, 2), "qc_status": "pending_review",
        }
        (staging / filenames[4]).write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
        for filename in filenames:
            (staging / filename).rename(args.output / filename)
    print(f"Saved {provenance['vessel_voxels']:,} vascular candidate voxels.", flush=True)


def main(argv, *, methods):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", required=True, choices=methods)
    parser.add_argument("--t1ce", required=True, type=Path)
    parser.add_argument("--brain", required=True, type=Path)
    parser.add_argument("--tumor", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args(argv)
    if args.threads < 1:
        parser.error("--threads must be positive.")
    else:
        extract(args)
