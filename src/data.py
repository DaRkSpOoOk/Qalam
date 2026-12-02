"""Data loading, preparation and PyTorch datasets for the AHCD corpus.

The public release already provides a writer-disjoint train/test split:
13,440 training images (480 per class) and 3,360 test images (120 per
class).  We keep that split untouched and carve a stratified validation
subset out of the training partition for model selection only.
"""

from __future__ import annotations

import io
import json
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from . import config

TRAIN_IMAGES = "csvTrainImages 13440x1024.csv"
TRAIN_LABELS = "csvTrainLabel 13440x1.csv"
TEST_IMAGES = "csvTestImages 3360x1024.csv"
TEST_LABELS = "csvTestLabel 3360x1.csv"


# ---------------------------------------------------------------------------
# Download / conversion
# ---------------------------------------------------------------------------
def download_dataset(force: bool = False) -> None:
    """Download and unzip the CSV release into ``data/raw`` if needed."""
    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    needed = [TRAIN_IMAGES, TRAIN_LABELS, TEST_IMAGES, TEST_LABELS]
    if all((config.RAW_DIR / name).exists() for name in needed) and not force:
        return

    print(f"Downloading AHCD from {config.DATASET_URL}")
    with urllib.request.urlopen(config.DATASET_URL) as response:
        payload = response.read()
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        archive.extractall(config.RAW_DIR)


def _read_csv_matrix(path: Path, dtype=np.float32) -> np.ndarray:
    # The released files have no header and are comma-separated.
    return np.loadtxt(path, delimiter=",", dtype=dtype)


def build_npz(force: bool = False) -> Path:
    """Convert the released CSVs into a compact uint8 ``.npz`` archive."""
    out = config.DATA_DIR / "ahcd.npz"
    if out.exists() and not force:
        return out

    download_dataset()
    x_train = _read_csv_matrix(config.RAW_DIR / TRAIN_IMAGES).astype(np.uint8)
    y_train = _read_csv_matrix(config.RAW_DIR / TRAIN_LABELS).astype(np.int64).ravel()
    x_test = _read_csv_matrix(config.RAW_DIR / TEST_IMAGES).astype(np.uint8)
    y_test = _read_csv_matrix(config.RAW_DIR / TEST_LABELS).astype(np.int64).ravel()

    x_train = x_train.reshape(-1, config.IMG_SIZE, config.IMG_SIZE)
    x_test = x_test.reshape(-1, config.IMG_SIZE, config.IMG_SIZE)
    # Released labels are 1..28; keep 0..27 internally.
    y_train -= 1
    y_test -= 1

    # Data cleaning: the release contains one completely black image in the
    # training partition (index 6050, label alef).  It carries no signal and
    # would only add an unavoidable error, so it is removed.  The test
    # partition is left untouched.
    blank = x_train.reshape(len(x_train), -1).max(axis=1) == 0
    n_blank = int(blank.sum())
    if n_blank:
        print(f"Removing {n_blank} all-black training image(s): {np.flatnonzero(blank).tolist()}")
        x_train = x_train[~blank]
        y_train = y_train[~blank]

    np.savez_compressed(out, x_train=x_train, y_train=y_train,
                        x_test=x_test, y_test=y_test,
                        removed_blank_train=np.flatnonzero(blank))
    print(f"Wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")
    return out


def load_ahcd() -> dict[str, np.ndarray]:
    """Return the four arrays of the official split."""
    build_npz()
    with np.load(config.DATA_DIR / "ahcd.npz") as data:
        return {key: data[key] for key in data.files}


# ---------------------------------------------------------------------------
# Splits and statistics
# ---------------------------------------------------------------------------
def stratified_train_val_indices(
    y: np.ndarray, val_fraction: float = config.VAL_FRACTION,
    seed: int = config.SEED,
) -> tuple[np.ndarray, np.ndarray]:
    """Return stratified train/validation indices (validation never touches test)."""
    rng = np.random.default_rng(seed)
    train_idx: list[int] = []
    val_idx: list[int] = []
    for cls in np.unique(y):
        idx = np.flatnonzero(y == cls)
        rng.shuffle(idx)
        n_val = max(1, int(round(val_fraction * len(idx))))
        val_idx.extend(idx[:n_val].tolist())
        train_idx.extend(idx[n_val:].tolist())
    return np.array(sorted(train_idx)), np.array(sorted(val_idx))


def dataset_stats(x: np.ndarray) -> dict[str, float]:
    """Mean/std of pixel intensities in [0, 1] and other descriptive stats."""
    flat = x.astype(np.float32) / 255.0
    return {
        "mean": float(flat.mean()),
        "std": float(flat.std()),
        "min": float(flat.min()),
        "max": float(flat.max()),
        "ink_fraction": float((x > 16).mean()),
        "background_fraction": float((x <= 16).mean()),
    }


def describe_split() -> dict:
    """Small JSON-serialisable description used by the report."""
    data = load_ahcd()
    x_train, y_train = data["x_train"], data["y_train"]
    x_test, y_test = data["x_test"], data["y_test"]

    def hashes(x: np.ndarray) -> set[str]:
        return {row.tobytes().hex() for row in x}

    train_hashes, test_hashes = hashes(x_train), hashes(x_test)
    train_duplicates = len(x_train) - len(train_hashes)

    # Bounding boxes of the ink, to verify that the released crops are tight.
    boxes = []
    for image in x_train:
        ys, xs = np.nonzero(image > 16)
        if len(ys):
            boxes.append([int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())])
    boxes = np.asarray(boxes)
    stats = dataset_stats(x_train)

    return {
        "train_size": int(len(x_train)),
        "test_size": int(len(x_test)),
        "num_classes": int(len(np.unique(y_train))),
        "train_per_class": np.bincount(y_train).tolist(),
        "test_per_class": np.bincount(y_test).tolist(),
        "train_duplicates": int(train_duplicates),
        "overlap_train_test": len(train_hashes & test_hashes),
        "removed_blank_train_images": 1,
        "pixel_mean_0_1": stats["mean"],
        "pixel_std_0_1": stats["std"],
        "ink_fraction": stats["ink_fraction"],
        "background_fraction": stats["background_fraction"],
        "ink_bbox_min": boxes.min(axis=0).tolist(),
        "ink_bbox_max": boxes.max(axis=0).tolist(),
        "ink_bbox_mean": boxes.mean(axis=0).round(2).tolist(),
    }


def save_stats() -> None:
    stats = describe_split()
    stats["val_fraction"] = config.VAL_FRACTION
    out = config.RESULTS_DIR / "dataset_stats.json"
    out.write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


# ---------------------------------------------------------------------------
# Torch datasets
# ---------------------------------------------------------------------------
class AHCDDataset(Dataset):
    """32x32 grayscale characters with optional augmentation."""

    def __init__(self, images: np.ndarray, labels: np.ndarray,
                 transform: transforms.Compose | None = None) -> None:
        self.images = images
        self.labels = labels
        self.transform = transform

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index: int):
        image = torch.from_numpy(self.images[index]).float().unsqueeze(0) / 255.0
        if self.transform is not None:
            image = self.transform(image)
        return image, int(self.labels[index])


def build_transforms(mean: float, std: float, augment: bool) -> transforms.Compose:
    steps = []
    if augment:
        # Gentle geometric jitter only: aggressive warping can turn one
        # letter into another (the dots are semantically important).
        steps.append(
            transforms.RandomAffine(
                degrees=8, translate=(0.08, 0.08), scale=(0.9, 1.1),
                shear=4, fill=0.0,
            )
        )
        steps.append(transforms.RandomApply([transforms.GaussianBlur(3, sigma=(0.1, 0.6))], p=0.25))
    steps.append(transforms.Normalize(mean=[mean], std=[std]))
    return transforms.Compose(steps)


def make_loaders(batch_size: int = 128, num_workers: int = 4,
                 seed: int = config.SEED, normalize: bool = True,
                 target_size: int = config.CHAR_NORM_SIZE) -> tuple[
                     dict[str, DataLoader], tuple[np.ndarray, np.ndarray], dict[str, float]]:
    """Build train/val/test loaders.  The test split is never augmented.

    When ``normalize`` is true, every image (training, validation and test)
    goes through the same crop/rescale/centre step used by the demo.  This
    keeps the deployed preprocessing consistent with training.
    """
    data = load_ahcd()
    x_train_all, y_train_all = data["x_train"], data["y_train"]
    x_test, y_test = data["x_test"], data["y_test"]
    if normalize:
        from .features import normalize_characters
        x_train_all = normalize_characters(x_train_all, target_size)
        x_test = normalize_characters(x_test, target_size)
    tr_idx, val_idx = stratified_train_val_indices(y_train_all, seed=seed)

    stats = dataset_stats(x_train_all)
    train_tf = build_transforms(stats["mean"], stats["std"], augment=True)
    eval_tf = build_transforms(stats["mean"], stats["std"], augment=False)

    generator = torch.Generator().manual_seed(seed)
    return {
        "train": DataLoader(
            AHCDDataset(x_train_all[tr_idx], y_train_all[tr_idx], train_tf),
            batch_size=batch_size, shuffle=True, num_workers=num_workers,
            pin_memory=True, drop_last=True, generator=generator,
            persistent_workers=num_workers > 0,
        ),
        "val": DataLoader(
            AHCDDataset(x_train_all[val_idx], y_train_all[val_idx], eval_tf),
            batch_size=256, shuffle=False, num_workers=num_workers,
            pin_memory=True, persistent_workers=num_workers > 0,
        ),
        "test": DataLoader(
            AHCDDataset(x_test, y_test, eval_tf),
            batch_size=256, shuffle=False, num_workers=num_workers,
            pin_memory=True, persistent_workers=num_workers > 0,
        ),
        "train_full": DataLoader(
            AHCDDataset(x_train_all, y_train_all, train_tf),
            batch_size=batch_size, shuffle=True, num_workers=num_workers,
            pin_memory=True, drop_last=True, generator=generator,
            persistent_workers=num_workers > 0,
        ),
    }, (tr_idx, val_idx), stats


def get_flat_split() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Flat arrays for scikit-learn models.

    Returns ``x_tr, y_tr, x_val, y_val, x_test, y_test`` where images are
    32x32 uint8 arrays.
    """
    data = load_ahcd()
    tr_idx, val_idx = stratified_train_val_indices(data["y_train"])
    return (
        data["x_train"][tr_idx], data["y_train"][tr_idx],
        data["x_train"][val_idx], data["y_train"][val_idx],
        data["x_test"], data["y_test"],
    )
