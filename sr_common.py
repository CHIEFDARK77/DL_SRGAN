"""Shared conventions for the SRGAN domain-shift / degradation project.

Both Person A (run_sr.py) and Person B (prepare_data.py, degrade.py, eval.py)
should import names, paths and the resize function from here, so that the
bicubic used to *make* LR images is the same one used for the bicubic baseline.
"""
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
SCALE = 4

DATASETS = ["set5", "set14", "bsd100", "urban100", "manga109"]
MODELS = ["bicubic", "srresnet", "srgan"]
CONDITIONS = ["clean", "noise5", "noise10", "noise20", "jpeg90", "jpeg50", "jpeg20"]

# Pretrained 4x weights from Lornatang/SRGAN-PyTorch (trained on an ImageNet subset).
WEIGHTS = {
    "srresnet": ROOT / "results" / "pretrained_models" / "SRResNet_x4-ImageNet.pth.tar",
    "srgan": ROOT / "results" / "pretrained_models" / "SRGAN_x4-ImageNet.pth.tar",
}


def hr_dir(dataset: str) -> Path:
    return ROOT / "data" / "hr" / dataset


def lr_dir(dataset: str, condition: str) -> Path:
    return ROOT / "data" / "lr" / dataset / condition


def sr_dir(model: str, dataset: str, condition: str) -> Path:
    return ROOT / "outputs" / "sr" / model / dataset / condition


# ---------------------------------------------------------------------------
# The ONE resize function. Use it for HR->LR downsampling and for the bicubic
# baseline upsampling. Recorded in SETUP_LOG.md.
# ---------------------------------------------------------------------------
RESIZE_FUNCTION = "PIL.Image.resize(..., Image.Resampling.BICUBIC)"


def bicubic_resize(img: Image.Image, size: tuple[int, int]) -> Image.Image:
    """Resize an RGB PIL image to size=(width, height) with PIL bicubic."""
    return img.resize(size, Image.Resampling.BICUBIC)


def load_rgb(path) -> Image.Image:
    return Image.open(path).convert("RGB")


def to_uint8(arr_01: np.ndarray) -> np.ndarray:
    """[0,1] float HxWx3 -> uint8 with rounding (not truncation)."""
    return np.clip(np.round(arr_01 * 255.0), 0, 255).astype(np.uint8)
