"""A compact convolutional network and its training loop.

The architecture is deliberately small: three VGG-style blocks with batch
normalisation, global average pooling and a single linear head.  On 32x32
inputs this is enough to learn stroke and dot structure without training
from scratch becoming unstable on a 13k-image dataset.
"""

from __future__ import annotations

import copy
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from . import config


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int,
                 dropout: float) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout2d(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class QalamCNN(nn.Module):
    """Small VGG-style CNN for 28-way Arabic character classification."""

    def __init__(self, num_classes: int = config.NUM_CLASSES) -> None:
        super().__init__()
        self.features = nn.Sequential(
            ConvBlock(1, 32, dropout=0.05),    # 32 -> 16
            ConvBlock(32, 64, dropout=0.10),   # 16 -> 8
            ConvBlock(64, 128, dropout=0.15),  # 8 -> 4
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.30),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x)
        return self.classifier(x)

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        """128-dimensional penultimate representation (for t-SNE)."""
        x = self.features(x)
        return torch.flatten(self.pool(x), 1)

    @property
    def gradcam_layer(self) -> nn.Module:
        # Output of the last convolution in the second block (64 x 8 x 8).
        # This layer gives finer localisation than the 4 x 4 map of the
        # final block while still carrying high-level stroke information.
        return self.features[1].block[3]


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device,
             criterion: nn.Module | None = None) -> tuple[float, float, np.ndarray, np.ndarray]:
    """Return (loss, accuracy, probabilities, labels)."""
    model.eval()
    losses, correct, total = 0.0, 0, 0
    all_probs, all_labels = [], []
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        logits = model(images)
        if criterion is not None:
            losses += criterion(logits, labels).item() * len(labels)
        probs = torch.softmax(logits, dim=1)
        all_probs.append(probs.cpu().numpy())
        all_labels.append(labels.cpu().numpy())
        correct += (probs.argmax(1) == labels).sum().item()
        total += len(labels)
    loss = losses / total if criterion is not None else float("nan")
    return loss, correct / total, np.concatenate(all_probs), np.concatenate(all_labels)


@torch.no_grad()
def extract_embeddings(model: nn.Module, loader: DataLoader,
                       device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    feats, labels = [], []
    for images, target in loader:
        feats.append(model.embed(images.to(device)).cpu().numpy())
        labels.append(target.numpy())
    return np.concatenate(feats), np.concatenate(labels)


def train_model(
    train_loader: DataLoader,
    val_loader: DataLoader | None,
    epochs: int = 30,
    lr: float = 1e-3,
    weight_decay: float = 5e-4,
    label_smoothing: float = 0.05,
    patience: int = 8,
    seed: int = config.SEED,
    device: torch.device | None = None,
    checkpoint: Path | None = None,
) -> tuple[nn.Module, dict, int]:
    """Train with AdamW + cosine schedule, early stopping on validation loss.

    If ``val_loader`` is None the model trains for exactly ``epochs``
    epochs (used for the final refit on the full training partition).
    Returns the model, the training history and the best epoch (1-based).
    """
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = QalamCNN().to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr,
                                  weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=1e-5,
    )

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [],
               "lr": [], "epoch_time": []}
    best_loss = float("inf")
    best_epoch = epochs
    best_state = copy.deepcopy(model.state_dict())
    stale = 0

    for epoch in range(1, epochs + 1):
        started = time.perf_counter()
        model.train()
        running_loss, correct, total = 0.0, 0, 0
        for images, labels in train_loader:
            images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * len(labels)
            correct += (logits.argmax(1) == labels).sum().item()
            total += len(labels)

        train_loss = running_loss / total
        train_acc = correct / total
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["lr"].append(optimizer.param_groups[0]["lr"])
        scheduler.step()

        if val_loader is not None:
            val_loss, val_acc, _, _ = evaluate(model, val_loader, device, criterion)
            history["val_loss"].append(val_loss)
            history["val_acc"].append(val_acc)
            if val_loss < best_loss - 1e-5:
                best_loss = val_loss
                best_epoch = epoch
                best_state = copy.deepcopy(model.state_dict())
                stale = 0
            else:
                stale += 1
        history["epoch_time"].append(time.perf_counter() - started)

        msg = f"epoch {epoch:02d}/{epochs} | train loss {train_loss:.4f} acc {train_acc:.4f}"
        if val_loader is not None:
            msg += f" | val loss {val_loss:.4f} acc {val_acc:.4f}"
        print(msg + f" | {history['epoch_time'][-1]:.1f}s", flush=True)

        if val_loader is not None and stale >= patience:
            print(f"Early stopping at epoch {epoch} (best epoch {best_epoch})")
            break

    if val_loader is not None:
        model.load_state_dict(best_state)
        history["best_epoch"] = best_epoch
        history["best_val_loss"] = best_loss
    else:
        history["best_epoch"] = epochs

    if checkpoint is not None:
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "state_dict": model.state_dict(),
            "class_names": config.CLASS_NAMES,
            "best_epoch": history["best_epoch"],
        }, checkpoint)

    return model, history, best_epoch
