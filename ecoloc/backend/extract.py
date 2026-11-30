"""Generate a brain mask and placement envelope from a local three-dimensional T1."""

import argparse
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import json

import nibabel as nib
from nibabel.processing import resample_from_to
import numpy as np

from .case import bundle_path, file_hash
from .imaging import DEFAULT_ENVELOPE_CLOSING_MM, DEFAULT_ENVELOPE_SMOOTH_MM, MaskVolume, envelope_surface
from .placement import atomic_json


def extract_envelope(t1_path, weights, output, threads, existing_brain=None):
    from HD_BET import hd_bet_prediction
    import torch

    checkpoint = weights / "fold_all" / "checkpoint_final.pth"
    if not checkpoint.is_file() or any(not (weights / name).is_file() for name in ("plans.json", "dataset.json")):
        raise ValueError("请提供完整的本地 HD-BET 权重目录")
    if not 1 <= threads <= 32:
        raise ValueError("线程数须在 1–32")
    if output.exists():
        raise ValueError("请为新的 HD-BET 试跑选用独立输出目录")
    reference = nib.load(t1_path)
    if len(reference.shape) != 3:
        raise ValueError("HD-BET 需要三维 T1 MRI")
    canonical = nib.as_closest_canonical(reference)

    output.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(prefix=".skullstrip-", dir=output.parent) as directory:
        stage = Path(directory)
        model_input = stage / "input.nii.gz"
        model_mask = stage / "model-mask.nii.gz"
        data = np.asarray(canonical.dataobj, dtype=np.float32)
        nib.save(nib.Nifti1Image(data, canonical.affine), model_input)
        hd_bet_prediction.folder_with_parameter_files = str(weights)
        device = torch.device("cpu")
        started = perf_counter()
        predictor = hd_bet_prediction.get_hdbet_predictor(use_tta=False, device=device)
        torch.set_num_threads(threads)
        predictor.predict_from_files(
            [[str(model_input)]], [str(model_mask)], save_probabilities=False, overwrite=True,
            num_processes_preprocessing=1, num_processes_segmentation_export=1,
        )
        inference_seconds = perf_counter() - started
        aligned = resample_from_to(nib.load(model_mask), (reference.shape, reference.affine), order=0)
        volumes = stage / "result"
        volumes.mkdir()
        mask_path = volumes / "hd-bet-mask.nii.gz"
        mask = np.asarray(aligned.dataobj) > 0
        nib.save(nib.Nifti1Image(mask.astype(np.uint8), reference.affine), mask_path)
        brain = MaskVolume.read(mask_path, "HD-BET 脑掩膜", reference=reference)
        started = perf_counter()
        mesh = envelope_surface(brain)
        mesh.save(volumes / "hd-bet-envelope.vtp")
        summary = {
            "source_sha256": file_hash(t1_path), "model_checkpoint_sha256": file_hash(checkpoint),
            "hd_bet_version": version("HD_BET"), "device": "cpu", "threads": threads,
            "inference_seconds": round(inference_seconds, 2), "envelope_seconds": round(perf_counter() - started, 2),
            "mask_voxels": int(mask.sum()), "envelope_triangles": mesh.n_cells, "open_edges": mesh.n_open_edges,
            "closing_mm": DEFAULT_ENVELOPE_CLOSING_MM, "smoothing_mm": DEFAULT_ENVELOPE_SMOOTH_MM,
            "interpretation": "Software trial; envelope requires local operator review.",
        }
        if existing_brain is not None and existing_brain.is_file():
            previous = MaskVolume.read(existing_brain, "已有去颅骨体积", positive_intensity=True, reference=reference)
            summary["dice_vs_bundle_brain"] = float(2 * np.sum(mask & previous.mask) / (mask.sum() + previous.mask.sum()))
        atomic_json(volumes / "verification.json", summary)
        volumes.rename(output)
    return {key: value for key, value in summary.items() if not key.endswith("sha256")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--t1", type=Path, help="three-dimensional T1 in NIfTI, MGZ or MGH format")
    inputs.add_argument("--braintrace", type=Path, help="BrainTRACE case folder (default: samples)")
    parser.add_argument("--weights", type=Path, required=True, help="local directory with HD-BET plans and fold_all")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    if args.t1 is not None:
        t1_path, existing_brain = args.t1.resolve(), None
    else:
        case_root = bundle_path(args.braintrace or Path("samples"))
        t1_path, existing_brain = case_root / "T1.mgz", case_root / "brain.mgz"
    result = extract_envelope(t1_path, args.weights.resolve(), args.out.resolve(), args.threads, existing_brain)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
