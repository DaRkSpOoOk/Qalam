"""Prepare the dataset, descriptive statistics and introductory figures."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from skimage.feature import hog
from torchvision import transforms

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config, data, evaluate, features


def plot_preprocessing(images: np.ndarray, labels: np.ndarray) -> None:
    """Original crop, geometric normalisation, and the resulting HOG map."""
    idx = np.flatnonzero(labels == 3)[0]  # theh: useful dots and a loop
    original = images[idx]
    normalised = features.normalize_characters(original[None])[0]
    _, hog_image = hog(normalised, visualize=True, **features.HOG_KWARGS)
    hog_image = np.sqrt(hog_image / (hog_image.max() + 1e-12))

    fig, axes = plt.subplots(1, 3, figsize=(5.4, 1.9))
    for ax, image, title in [
        (axes[0], original, "original crop"),
        (axes[1], normalised, "normalised"),
        (axes[2], hog_image, "HOG"),
    ]:
        ax.imshow(image, cmap="gray")
        ax.set_title(title, fontsize=8)
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        for spine in ax.spines.values():
            spine.set_linewidth(0.5)
    fig.subplots_adjust(wspace=0.05)
    evaluate.save_figure(fig, "fig_preprocessing")


def main() -> None:
    data.build_npz(force=False)
    data.save_stats()

    arrays = data.load_ahcd()
    x_train, y_train = arrays["x_train"], arrays["y_train"]
    print(f"train={x_train.shape} test={arrays['x_test'].shape}")

    evaluate.plot_samples(x_train, y_train)
    evaluate.plot_intensity_histogram(x_train)
    plot_preprocessing(x_train, y_train)

    # Augmentation preview on a normalised character (the actual CNN input).
    augment = transforms.RandomAffine(
        degrees=8, translate=(0.08, 0.08), scale=(0.9, 1.1), shear=4, fill=0.0,
    )
    x_normalised = features.normalize_characters(x_train)
    evaluate.plot_augmentations(x_normalised, y_train, augment)
    print("Saved data figures to", config.FIGURE_DIR)


if __name__ == "__main__":
    main()
