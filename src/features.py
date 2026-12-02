"""Feature extraction for the classical pipelines."""

from __future__ import annotations

import numpy as np
from skimage.feature import hog

from . import config


HOG_KWARGS = dict(
    orientations=9,
    pixels_per_cell=(4, 4),
    cells_per_block=(2, 2),
    block_norm="L2-Hys",
    feature_vector=True,
)


def hog_features(images: np.ndarray) -> np.ndarray:
    """Compute HOG descriptors for a stack of 32x32 uint8 images.

    With 4x4 cells and 2x2 blocks the descriptor has 1,764 dimensions.
    HOG is used as a strong, fixed feature extractor so that the classical
    classifiers compete on representation rather than on tuning effort.
    """
    return np.asarray([hog(image, **HOG_KWARGS) for image in images],
                      dtype=np.float32)


def flatten_pixels(images: np.ndarray) -> np.ndarray:
    """Raw pixel baseline in [0, 1]."""
    return images.reshape(len(images), -1).astype(np.float32) / 255.0


def normalize_characters(images: np.ndarray,
                         target_size: int = config.CHAR_NORM_SIZE) -> np.ndarray:
    """Crop each character to its ink, rescale and centre it on 32x32.

    The released AHCD crops are segmented but not size- or position-
    normalised: the ink occupies roughly half of the frame and can sit a
    few pixels off centre.  Hand-crafted descriptors are sensitive to that
    variation, so the classical pipelines receive this standard
    character-normalisation step.  ``target_size`` was chosen on the
    validation split (24 px gave the best HOG+SVM validation accuracy).
    """
    from PIL import Image

    out = np.zeros_like(images)
    for i, image in enumerate(images):
        mask = image > 16
        if not mask.any():
            out[i] = image
            continue
        ys, xs = np.nonzero(mask)
        crop = image[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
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
        out[i] = canvas
    return out
