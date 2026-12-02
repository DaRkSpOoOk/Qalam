"""Shared inference helpers for scripts, notebooks and the web demo."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image

from . import config
from .cnn import QalamCNN
from .data import dataset_stats, load_ahcd


def to_uint8_gray(image: np.ndarray) -> np.ndarray:
    """Convert an RGB/RGBA/float image to a white-ink, black-background uint8 map."""
    array = np.asarray(image)
    if array.ndim == 3:
        if array.shape[2] == 4:
            alpha = array[..., 3:4].astype(np.float32) / 255.0
            rgb = array[..., :3].astype(np.float32)
            array = rgb * alpha  # transparent canvas -> black
        array = array[..., :3].mean(axis=2)
    array = array.astype(np.float32)
    if array.max() <= 1.0:
        array *= 255.0
    # Scans and screenshots are usually dark ink on a light page.
    if array.mean() > 127:
        array = 255.0 - array
    return np.clip(array, 0, 255).astype(np.uint8)


def preprocess_character(image: np.ndarray,
                         target_size: int = config.CHAR_NORM_SIZE) -> np.ndarray:
    """Crop the ink, rescale it and centre it on a 32x32 black canvas.

    The AHCD crops contain a character roughly 16 pixels wide inside a
    32x32 frame.  ``target_size`` reproduces that scale so that drawings
    from the demo are not silently out of distribution.
    """
    gray = to_uint8_gray(image)
    mask = gray > 16
    if not mask.any():
        return np.zeros((config.IMG_SIZE, config.IMG_SIZE), dtype=np.uint8)

    ys, xs = np.nonzero(mask)
    crop = gray[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    height, width = crop.shape
    scale = target_size / max(height, width)
    new_w = max(1, int(round(width * scale)))
    new_h = max(1, int(round(height * scale)))
    resized = np.asarray(
        Image.fromarray(crop).resize((new_w, new_h), Image.LANCZOS)
    )

    canvas = np.zeros((config.IMG_SIZE, config.IMG_SIZE), dtype=np.uint8)
    top = (config.IMG_SIZE - new_h) // 2
    left = (config.IMG_SIZE - new_w) // 2
    canvas[top:top + new_h, left:left + new_w] = resized
    return canvas


def load_cnn(path: Path | None = None, device: str | None = None):
    """Load the trained CNN and return ``(model, device, mean, std)``."""
    path = path or config.MODEL_DIR / "cnn_qalam.pt"
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model = QalamCNN().to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    if "mean" in checkpoint and "std" in checkpoint:
        mean, std = float(checkpoint["mean"]), float(checkpoint["std"])
    else:
        stats = dataset_stats(load_ahcd()["x_train"])
        mean, std = stats["mean"], stats["std"]
    return model, device, mean, std


@torch.no_grad()
def predict_proba(model, image: np.ndarray, device, mean: float, std: float) -> np.ndarray:
    """Predict class probabilities for one 32x32 uint8 image."""
    tensor = torch.from_numpy(np.asarray(image)).float().unsqueeze(0).unsqueeze(0) / 255.0
    tensor = (tensor - mean) / std
    tensor = tensor.to(device)
    return torch.softmax(model(tensor), dim=1).cpu().numpy()[0]


def top_k(probabilities: np.ndarray, k: int = 3) -> list[tuple[str, float]]:
    order = np.argsort(-probabilities)[:k]
    return [(config.CLASS_NAMES[i], float(probabilities[i])) for i in order]
