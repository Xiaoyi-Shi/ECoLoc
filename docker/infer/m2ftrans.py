#!/usr/bin/env python3
import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path

import nibabel as nib
import numpy as np
import torch


MODALITIES = ("flair", "t1ce", "t1", "t2")
ALIASES = {
    "flair": ("flair", "fla"),
    "t1ce": ("t1ce", "t1c", "ce"),
    "t1": ("t1",),
    "t2": ("t2",),
}
CENTER_PRIORITY = ("t1", "t1ce", "flair", "t2")
PATCH_SIZE = 80
MIN_CROP_SIZE = 128


def _legacy_numpy_scalar(*args):
    return np._core.multiarray.scalar(*args)


_legacy_numpy_scalar.__module__ = "numpy.core.multiarray"
_legacy_numpy_scalar.__name__ = "scalar"


def discover_modalities(input_dir: Path) -> dict[str, Path]:
    if not input_dir.is_dir():
        raise ValueError(f"Input directory does not exist: {input_dir}")
    found = {}
    for modality, aliases in ALIASES.items():
        matches = [
            path
            for alias in aliases
            for suffix in (".nii.gz", ".nii")
            if (path := input_dir / f"{alias}{suffix}").is_file()
        ]
        if len(matches) > 1:
            raise ValueError(
                f"Multiple files found for {modality}: "
                + ", ".join(path.name for path in matches)
            )
        if matches:
            found[modality] = matches[0]
    if not found:
        raise ValueError(
            "No NIfTI modalities found. Expected flair/t1ce/t1/t2.nii[.gz]."
        )
    return found


def choose_center(modalities: dict[str, Path]) -> str:
    return next(name for name in CENTER_PRIORITY if name in modalities)


def expanded_bounds(mask: np.ndarray, minimum: int = MIN_CROP_SIZE) -> tuple[slice, ...]:
    if mask.ndim != 3 or not mask.any():
        raise ValueError("Brain mask is empty or not 3D")
    coordinates = np.where(mask)
    bounds = []
    for axis, size in enumerate(mask.shape):
        start = int(coordinates[axis].min())
        stop = int(coordinates[axis].max()) + 1
        target = min(size, max(minimum, stop - start))
        if stop - start < target:
            start = max(0, start - (target - (stop - start)) // 2)
            stop = start + target
            if stop > size:
                stop = size
                start = size - target
        bounds.append(slice(start, stop))
    return tuple(bounds)


def sliding_starts(length: int, patch: int = PATCH_SIZE) -> list[int]:
    if length < patch:
        raise ValueError(f"Input dimension {length} is smaller than patch size {patch}")
    stride = patch // 2
    starts = list(range(0, length - patch + 1, stride))
    last = length - patch
    if starts[-1] != last:
        starts.append(last)
    return starts


def run_brainles(
    inputs: dict[str, Path], output_dir: Path, reference: str | None = None
) -> tuple[dict[str, Path], Path, str]:
    from brainles_hd_bet import utils as bet_utils
    from brainles_preprocessing.modality import CenterModality, Modality
    from brainles_preprocessing.preprocessor import AtlasCentricPreprocessor
    from brainles_preprocessing.registration import ANTsRegistrator

    atlas = Path(os.environ["ECOLOC_BRAINLES_ATLAS"])
    bet_weights = Path(os.environ["ECOLOC_BRAINLES_BET"])
    # BrainLes 0.0.11 checks these exact paths before loading each fold.
    required = [atlas / "brats_sri24.nii", *(bet_weights / f"{fold}.model" for fold in range(5))]
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(f"Required offline artifact: {path}")
    bet_utils.folder_with_parameter_files = bet_weights

    class LinearANTsRegistrator(ANTsRegistrator):
        def transform(self, *args, interpolator="linear", **kwargs):
            return super().transform(
                *args, interpolator=interpolator, **kwargs
            )

    work_dir = output_dir / "work"
    preprocessed_dir = work_dir / "preprocessed"
    transformations_dir = work_dir / "transformations"
    logs_dir = work_dir / "logs"
    for path in (preprocessed_dir, transformations_dir, logs_dir):
        path.mkdir(parents=True, exist_ok=True)

    center_name = reference or choose_center(inputs)
    outputs = {
        name: preprocessed_dir / f"{name}_bet.nii.gz" for name in inputs
    }

    def modality_kwargs(name: str) -> dict:
        return {
            "modality_name": name,
            "input_path": inputs[name],
            "raw_bet_output_path": outputs[name],
            "atlas_correction": True,
            "n4_bias_correction": False,
        }

    center = CenterModality(
        **modality_kwargs(center_name),
        bet_mask_output_path=preprocessed_dir / f"{center_name}_brain_mask.nii.gz",
    )
    moving = [
        Modality(**modality_kwargs(name)) for name in inputs if name != center_name
    ]
    preprocessor = AtlasCentricPreprocessor(
        center_modality=center,
        moving_modalities=moving,
        registrator=LinearANTsRegistrator(),
        atlas_image_path=atlas / "brats_sri24.nii",
        temp_folder=work_dir / "temp",
        use_gpu=True,
        limit_cuda_visible_devices="0",
    )
    preprocessor.run(
        save_dir_transformations=transformations_dir,
        log_file=logs_dir / "preprocessing.log",
    )
    return outputs, transformations_dir, center_name


def load_and_normalize(
    paths: dict[str, Path], present: dict[str, Path]
) -> tuple[np.ndarray, nib.Nifti1Image, tuple[slice, ...]]:
    images = {name: nib.load(path) for name, path in paths.items()}
    shapes = {image.shape for image in images.values()}
    if len(shapes) != 1:
        raise ValueError(f"Preprocessed modalities have different shapes: {shapes}")
    shape = next(iter(shapes))
    if len(shape) != 3:
        raise ValueError(f"Expected 3D NIfTI images, got shape {shape}")

    volume = np.zeros((4, *shape), dtype=np.float32)
    for channel, name in enumerate(MODALITIES):
        if name in images:
            data = np.asarray(images[name].dataobj, dtype=np.float32)
            if not np.isfinite(data).all():
                raise ValueError(f"{name} contains NaN or Inf")
            volume[channel] = data

    brain = np.any(volume != 0, axis=0)
    bounds = expanded_bounds(brain)
    cropped = volume[(slice(None), *bounds)]
    cropped_brain = np.any(cropped != 0, axis=0)
    for channel, name in enumerate(MODALITIES):
        if name not in present:
            continue
        values = cropped[channel][cropped_brain]
        std = float(values.std())
        if values.size == 0 or not np.isfinite(std) or std <= 1e-8:
            raise ValueError(f"Cannot normalize {name}: empty or constant brain intensities")
        cropped[channel] = (cropped[channel] - float(values.mean())) / std

    reference = images[next(name for name in MODALITIES if name in images)]
    return np.ascontiguousarray(cropped), reference, bounds


def load_model(checkpoint_path: Path) -> torch.nn.Module:
    from models import fusiontrans

    safe_numpy_types = [_legacy_numpy_scalar, np.dtype, type(np.dtype(np.float64))]
    with torch.serialization.safe_globals(safe_numpy_types):
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or "state_dict" not in checkpoint:
        raise ValueError("Expected an official checkpoint containing 'state_dict'")
    state_dict = {
        key.removeprefix("module."): value
        for key, value in checkpoint["state_dict"].items()
    }
    model = fusiontrans.Model(num_cls=4)
    model.load_state_dict(state_dict, strict=True)
    model.is_training = False
    return model.cuda().eval()


def infer(
    volume: np.ndarray,
    modality_mask: list[bool],
    model: torch.nn.Module,
    amp: bool,
) -> np.ndarray:
    _, height, width, depth = volume.shape
    starts = [
        sliding_starts(length) for length in (height, width, depth)
    ]
    prediction = torch.zeros(
        (1, 4, height, width, depth), device="cuda", dtype=torch.float32
    )
    weight = torch.zeros(
        (1, 1, height, width, depth), device="cuda", dtype=torch.float32
    )
    mask = torch.tensor([modality_mask], dtype=torch.bool, device="cuda")

    with torch.inference_mode():
        for h in starts[0]:
            for w in starts[1]:
                for d in starts[2]:
                    patch = torch.from_numpy(
                        volume[:, h : h + PATCH_SIZE, w : w + PATCH_SIZE, d : d + PATCH_SIZE]
                    ).unsqueeze(0).cuda(non_blocking=True)
                    with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                        part = model(patch, mask)
                    prediction[
                        :, :, h : h + PATCH_SIZE, w : w + PATCH_SIZE, d : d + PATCH_SIZE
                    ] += part.float()
                    weight[
                        :, :, h : h + PATCH_SIZE, w : w + PATCH_SIZE, d : d + PATCH_SIZE
                    ] += 1

    return (prediction / weight).argmax(dim=1)[0].byte().cpu().numpy()


def save_atlas_segmentation(
    cropped_seg: np.ndarray,
    reference: nib.Nifti1Image,
    bounds: tuple[slice, ...],
    output_path: Path,
) -> None:
    full = np.zeros(reference.shape, dtype=np.uint8)
    converted = cropped_seg.copy()
    converted[converted == 3] = 4
    full[bounds] = converted
    header = reference.header.copy()
    header.set_data_dtype(np.uint8)
    nib.save(nib.Nifti1Image(full, reference.affine, header), output_path)


def inverse_to_native(
    atlas_labels: Path,
    native_labels: Path,
    inputs: dict[str, Path],
    center_name: str,
    transformations_dir: Path,
    log_path: Path,
    valid_labels: tuple[int, ...] = (0, 1, 2, 4),
) -> None:
    from brainles_preprocessing.transform import Transform

    Transform(transformations_dir).apply(
        target_modality_name=center_name,
        target_modality_img=inputs[center_name],
        moving_image=atlas_labels,
        output_img_path=native_labels,
        log_file_path=log_path,
        interpolator="genericLabel",
        inverse=True,
    )
    image = nib.load(native_labels)
    data = np.rint(np.asarray(image.dataobj)).astype(np.uint8)
    data[~np.isin(data, valid_labels)] = 0
    header = image.header.copy()
    header.set_data_dtype(np.uint8)
    nib.save(nib.Nifti1Image(data, image.affine, header), native_labels)


def save_binary_masks(native_seg: Path, output_dir: Path) -> None:
    image = nib.load(native_seg)
    data = np.asarray(image.dataobj, dtype=np.uint8)
    masks = {
        "whole_tumor.nii.gz": np.isin(data, (1, 2, 4)),
        "tumor_core.nii.gz": np.isin(data, (1, 4)),
        "enhancing_tumor.nii.gz": data == 4,
    }
    for filename, mask in masks.items():
        header = image.header.copy()
        header.set_data_dtype(np.uint8)
        nib.save(
            nib.Nifti1Image(mask.astype(np.uint8), image.affine, header),
            output_dir / filename,
        )


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def self_test() -> None:
    assert sliding_starts(80) == [0]
    assert sliding_starts(81) == [0, 1]
    assert sliding_starts(160) == [0, 40, 80]
    mask = np.zeros((240, 240, 155), dtype=bool)
    mask[100:110, 100:120, 70:75] = True
    assert tuple(item.stop - item.start for item in expanded_bounds(mask)) == (128, 128, 128)
    with tempfile.TemporaryDirectory() as temporary:
        case = Path(temporary)
        (case / "flair.nii.gz").touch()
        (case / "ce.nii.gz").touch()
        (case / "t1.nii.gz").touch()
        found = discover_modalities(case)
        assert tuple(found) == ("flair", "t1ce", "t1")
        assert choose_center(found) == "t1"
    print("self-test passed")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="BrainLes preprocessing + M2FTrans v1 BraTS2021 inference"
    )
    parser.add_argument("--input", type=Path, help="Case directory with NIfTI modalities")
    parser.add_argument("--output", type=Path, help="Output directory")
    parser.add_argument("--checkpoint", type=Path, help="m2ftransv1_brats2021_80.pth")
    parser.add_argument("--reference", choices=MODALITIES, help="Use this input modality as the native reference")
    parser.add_argument(
        "--no-amp", action="store_false", dest="amp", help="Disable FP16 autocast"
    )
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        self_test()
        return
    if not args.input or not args.output or not args.checkpoint:
        parser.error("--input, --output and --checkpoint are required")
    if not args.checkpoint.is_file():
        parser.error(f"Checkpoint does not exist: {args.checkpoint}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; run the container with --gpus all")

    inputs = discover_modalities(args.input)
    if args.reference is not None and args.reference not in inputs:
        parser.error("--reference must be one of the available input modalities")
    args.output.mkdir(parents=True, exist_ok=True)
    preprocessed, transformations, center_name = run_brainles(inputs, args.output, args.reference)
    native_brain_mask = args.output / "brain_mask_native.nii.gz"
    inverse_to_native(
        preprocessed[center_name].with_name(f"{center_name}_brain_mask.nii.gz"),
        native_brain_mask,
        inputs,
        center_name,
        transformations,
        args.output / "work" / "logs" / "inverse_brain_mask.log",
        valid_labels=(0, 1),
    )
    volume, reference, bounds = load_and_normalize(preprocessed, inputs)
    modality_mask = [name in inputs for name in MODALITIES]
    model = load_model(args.checkpoint)
    cropped_seg = infer(volume, modality_mask, model, args.amp)

    atlas_seg = args.output / "segmentation_brats_space.nii.gz"
    native_seg = args.output / "segmentation_native.nii.gz"
    save_atlas_segmentation(cropped_seg, reference, bounds, atlas_seg)
    inverse_to_native(
        atlas_seg,
        native_seg,
        inputs,
        center_name,
        transformations,
        args.output / "work" / "logs" / "inverse_transform.log",
    )
    save_binary_masks(native_seg, args.output)

    properties = torch.cuda.get_device_properties(0)
    qc = {
        "model": "M2FTrans_v1_BraTS2021_80",
        "checkpoint": args.checkpoint.name,
        "checkpoint_sha256": file_sha256(args.checkpoint),
        "present_modalities": list(inputs),
        "missing_modalities": [name for name in MODALITIES if name not in inputs],
        "modality_mask_flair_t1ce_t1_t2": modality_mask,
        "registration_center": center_name,
        "input_sha256": {name: file_sha256(path) for name, path in inputs.items()},
        "brain_mask": {"path": native_brain_mask.name, "source": "BrainLes HD-BET", "space": "native"},
        "input_spacing_mm": {
            name: [float(value) for value in nib.load(path).header.get_zooms()[:3]]
            for name, path in inputs.items()
        },
        "atlas_shape": list(reference.shape),
        "crop_bounds": [[item.start, item.stop] for item in bounds],
        "crop_shape": list(volume.shape[1:]),
        "amp": args.amp,
        "intensity_interpolator": "linear",
        "gpu": properties.name,
        "gpu_memory_mib": round(properties.total_memory / 1024**2),
        "labels": {"0": "background", "1": "NCR/NET", "2": "edema", "4": "enhancing tumor"},
    }
    (args.output / "qc.json").write_text(
        json.dumps(qc, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Done: {native_seg}")


if __name__ == "__main__":
    main()
