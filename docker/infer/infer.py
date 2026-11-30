"""vesselFM inference using the upstream model and preprocessing."""

import os
from pathlib import Path

import monai
import numpy as np
import torch
import yaml
from monai.inferers import SlidingWindowInferer
from monai.networks.nets import DynUNet
from monai.transforms import ScaleIntensityRangePercentiles


WEIGHTS = "bwittmann/vesselFM@dd70bbdd2b9de06b1316b4d1105bda9766c24fd7/vesselFM_all.pt"
WEIGHTS_SHA256 = "8a6f1e0939e76cd0737c344d2ad3f56767c67cafa8bd3a5faef129d4879733c6"


def predict(values, threads, device):
    torch.set_num_threads(threads)
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("vesselFM requires CUDA, or use --device cpu.")
    device = torch.device(device)
    directory = Path(__file__).resolve().parent
    config = yaml.safe_load((directory / "model.yaml").read_text(encoding="utf-8"))
    config.pop("_target_")
    model = DynUNet(**config)
    score_file = Path(os.environ["ECOLOC_VESSELFM_CHECKPOINT"])
    model.load_state_dict(torch.load(score_file, map_location="cpu", weights_only=True))
    model.to(device).eval()

    patch = (128, 128, 128)
    infer = SlidingWindowInferer(
        roi_size=patch, sw_batch_size=1, overlap=0.5, mode="constant",
        sw_device=device, device=torch.device("cpu"),
    )
    # Use the same z/y/x axis order as the upstream SimpleITK reader.
    volume = np.ascontiguousarray(values.transpose(2, 1, 0))
    normalize = ScaleIntensityRangePercentiles(1, 99, 0, 1, clip=True)
    with torch.inference_mode():
        inputs = normalize(volume[None]).as_tensor().unsqueeze(0)
        output = infer(inputs, model)[0, 0].sigmoid().numpy().transpose(2, 1, 0)
    return output, {
        "weights": WEIGHTS, "weights_sha256": WEIGHTS_SHA256, "torch_version": torch.__version__,
        "monai_version": monai.__version__, "patch_size": list(patch), "overlap": 0.5,
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
    }
