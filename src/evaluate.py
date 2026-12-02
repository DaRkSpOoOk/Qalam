"""Evaluation metrics, statistical tests and report-quality figures."""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (accuracy_score, cohen_kappa_score,
                             confusion_matrix, f1_score, precision_recall_fscore_support,
                             top_k_accuracy_score)

from . import config

# ---------------------------------------------------------------------------
# House style: serif, thin black rules, greys only.  Suitable for print.
# ---------------------------------------------------------------------------
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif"],
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "legend.fontsize": 8,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "axes.edgecolor": "black",
    "axes.labelcolor": "black",
    "xtick.color": "black",
    "ytick.color": "black",
    "text.color": "black",
    "axes.linewidth": 0.7,
    "axes.grid": True,
    "grid.color": "0.86",
    "grid.linewidth": 0.5,
    "legend.frameon": False,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 130,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.03,
})

GREY = "0.35"
DARK = "0.05"


def save_figure(fig: plt.Figure, name: str, also_png: bool = True) -> None:
    fig.savefig(config.FIGURE_DIR / f"{name}.pdf")
    if also_png:
        fig.savefig(config.FIGURE_DIR / f"{name}.png")
    plt.close(fig)


def to_jsonable(obj):
    if isinstance(obj, dict):
        return {k: to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(to_jsonable(payload), indent=2))


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def wilson_interval(correct: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    if total == 0:
        return 0.0, 0.0
    p = correct / total
    denom = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denom
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def bootstrap_ci(y_true: np.ndarray, y_pred: np.ndarray, metric: str = "accuracy",
                 n_boot: int = 2000, seed: int = config.SEED) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    values = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        if metric == "accuracy":
            values[i] = accuracy_score(y_true[idx], y_pred[idx])
        else:
            values[i] = f1_score(y_true[idx], y_pred[idx], average="macro",
                                 zero_division=0)
    return float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray,
                    y_prob: np.ndarray | None = None) -> dict:
    """Main classification metrics for the 28-way balanced problem."""
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(config.NUM_CLASSES)), zero_division=0)
    out = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "kappa": float(cohen_kappa_score(y_true, y_pred)),
        "per_class": {
            "precision": precision.tolist(),
            "recall": recall.tolist(),
            "f1": f1.tolist(),
            "support": support.tolist(),
        },
        "n": int(len(y_true)),
    }
    ci_low, ci_high = wilson_interval(int((y_true == y_pred).sum()), len(y_true))
    out["accuracy_ci95"] = [ci_low, ci_high]
    if y_prob is not None:
        out["top3_accuracy"] = float(
            top_k_accuracy_score(y_true, y_prob, k=3,
                                 labels=list(range(config.NUM_CLASSES))))
        out["mean_confidence"] = float(y_prob.max(axis=1).mean())
    return out


def mcnemar_test(y_true: np.ndarray, pred_a: np.ndarray,
                 pred_b: np.ndarray) -> dict:
    """McNemar test with continuity correction (chi-square, 1 df)."""
    from scipy.stats import chi2, binom
    a_correct = pred_a == y_true
    b_correct = pred_b == y_true
    n01 = int(np.sum(a_correct & ~b_correct))  # only A right
    n10 = int(np.sum(~a_correct & b_correct))  # only B right
    if n01 + n10 == 0:
        return {"statistic": 0.0, "p_value": 1.0, "only_a": n01, "only_b": n10}
    if n01 + n10 < 25:
        p = float(2 * binom.cdf(min(n01, n10), n01 + n10, 0.5))
        stat = float(min(n01, n10))
    else:
        stat = (abs(n01 - n10) - 1) ** 2 / (n01 + n10)
        p = float(chi2.sf(stat, df=1))
    return {"statistic": stat, "p_value": p, "only_a": n01, "only_b": n10}


def confusion_pairs(y_true: np.ndarray, y_pred: np.ndarray,
                    top_n: int = 12) -> list[dict]:
    cm = confusion_matrix(y_true, y_pred, labels=list(range(config.NUM_CLASSES)))
    np.fill_diagonal(cm, 0)
    pairs = []
    for i in range(config.NUM_CLASSES):
        for j in range(config.NUM_CLASSES):
            if cm[i, j] > 0:
                pairs.append({
                    "true": config.CLASS_NAMES[i],
                    "pred": config.CLASS_NAMES[j],
                    "count": int(cm[i, j]),
                    "true_index": i,
                    "pred_index": j,
                })
    pairs.sort(key=lambda row: row["count"], reverse=True)
    return pairs[:top_n]


def dot_group_error_share(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Share of errors that stay inside a dot-defined letter family."""
    errors = y_true != y_pred
    same_group = np.array([
        config.CLASS_TO_GROUP[config.CLASS_NAMES[t]]
        == config.CLASS_TO_GROUP[config.CLASS_NAMES[p]]
        for t, p in zip(y_true[errors], y_pred[errors])
    ])
    total = int(errors.sum())
    within = int(same_group.sum())
    return {
        "errors": total,
        "within_dot_group": within,
        "across_groups": total - within,
        "within_share": within / total if total else 0.0,
    }


def selective_curve(y_true: np.ndarray, y_prob: np.ndarray,
                    coverages: np.ndarray | None = None) -> dict:
    """Accuracy as a function of the fraction of accepted predictions.

    Confidence is the margin between the top two class scores.  Using a
    margin instead of the maximum probability makes the comparison less
    sensitive to each model's calibration.
    """
    if coverages is None:
        coverages = np.linspace(0.05, 1.0, 20)
    ordered = np.sort(y_prob, axis=1)
    confidence = ordered[:, -1] - ordered[:, -2]
    pred = y_prob.argmax(axis=1)
    order = np.argsort(-confidence, kind="stable")
    accs, keep = [], []
    for coverage in coverages:
        n = max(1, int(round(coverage * len(y_true))))
        idx = order[:n]
        accs.append(float((pred[idx] == y_true[idx]).mean()))
        keep.append(coverage)
    # AURC: area under risk (1 - accuracy) as a function of coverage.
    risk = 1 - np.asarray(accs)
    trapezoid = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    aurc = float(trapezoid(risk, keep) / (keep[-1] - keep[0]))
    return {"coverage": keep, "accuracy": accs, "aurc": aurc,
            "accuracy_at": {f"{int(c*100)}": accs[int(np.argmin(np.abs(coverages - c)))]
                            for c in (0.8, 0.9, 0.95, 1.0)}}


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def plot_samples(images: np.ndarray, labels: np.ndarray, name: str = "fig_samples") -> None:
    """One example per class, 4 rows x 7 columns."""
    fig, axes = plt.subplots(4, 7, figsize=(7.0, 4.2))
    for cls, ax in enumerate(axes.ravel()):
        idx = np.flatnonzero(labels == cls)[0]
        ax.imshow(images[idx], cmap="gray", vmin=0, vmax=255)
        ax.set_title(f"{cls + 1}. {config.CLASS_NAMES[cls]}", fontsize=8)
        ax.set_xticks([]); ax.set_yticks([])
        ax.grid(False)
        for spine in ax.spines.values():
            spine.set_linewidth(0.5)
            spine.set_color("0.6")
    fig.subplots_adjust(wspace=0.08, hspace=0.35)
    save_figure(fig, name)


def plot_intensity_histogram(images: np.ndarray, name: str = "fig_intensity") -> None:
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    ax.hist(images.ravel(), bins=64, color=GREY, edgecolor="none")
    ax.set_yscale("log")
    ax.set_xlabel("Pixel intensity (0–255)")
    ax.set_ylabel("Count (log scale)")
    ax.set_title("Intensity distribution (training set)")
    save_figure(fig, name)


def plot_augmentations(images: np.ndarray, labels: np.ndarray,
                       transform, name: str = "fig_augmentation") -> None:
    """Original plus five augmented versions of the same character."""
    import torch
    idx = np.flatnonzero(labels == 3)[0]
    base = torch.from_numpy(images[idx]).float().unsqueeze(0) / 255.0
    versions = [base]
    for _ in range(5):
        versions.append(transform(base))
    fig, axes = plt.subplots(1, 6, figsize=(7.2, 1.5))
    for i, (ax, version) in enumerate(zip(axes, versions)):
        ax.imshow(version.squeeze().numpy(), cmap="gray", vmin=0, vmax=1)
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        ax.set_title("original" if i == 0 else f"aug. {i}", fontsize=8)
        for spine in ax.spines.values():
            spine.set_linewidth(0.5)
    fig.subplots_adjust(wspace=0.05)
    save_figure(fig, name)


def plot_training_curves(history: dict, best_epoch: int,
                         name: str = "fig_training") -> None:
    epochs = np.arange(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6))
    axes[0].plot(epochs, history["train_loss"], color=DARK, lw=1.2, label="train")
    if history.get("val_loss"):
        axes[0].plot(epochs, history["val_loss"], color=GREY, lw=1.2,
                     ls="--", label="validation")
    axes[0].axvline(best_epoch, color="0.6", lw=0.7, ls=":")
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Cross-entropy loss")
    axes[0].set_title("Loss"); axes[0].legend(loc="upper right")
    axes[1].plot(epochs, history["train_acc"], color=DARK, lw=1.2, label="train")
    if history.get("val_acc"):
        axes[1].plot(epochs, history["val_acc"], color=GREY, lw=1.2,
                     ls="--", label="validation")
    axes[1].axvline(best_epoch, color="0.6", lw=0.7, ls=":")
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Accuracy")
    axes[1].set_title("Accuracy"); axes[1].legend(loc="lower right")
    fig.tight_layout()
    save_figure(fig, name)


def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray,
                          name: str = "fig_confusion") -> None:
    from matplotlib.colors import LogNorm

    cm = confusion_matrix(y_true, y_pred, labels=list(range(config.NUM_CLASSES)))
    cm = cm / cm.sum(axis=1, keepdims=True)
    cm_masked = np.ma.masked_where(cm <= 0, cm)
    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    im = ax.imshow(cm_masked, cmap="Greys", norm=LogNorm(vmin=1e-3, vmax=1.0),
                   interpolation="nearest")
    ax.set_xticks(range(config.NUM_CLASSES))
    ax.set_yticks(range(config.NUM_CLASSES))
    ax.set_xticklabels(config.CLASS_NAMES, rotation=90, fontsize=6)
    ax.set_yticklabels(config.CLASS_NAMES, fontsize=6)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.grid(False)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label("Fraction of true class (log scale)", fontsize=8)
    cbar.set_ticks([0.001, 0.01, 0.1, 1.0])
    cbar.ax.set_yticklabels(["0.1%", "1%", "10%", "100%"], fontsize=7)
    fig.tight_layout()
    save_figure(fig, name)


def plot_per_class_f1(y_true: np.ndarray, y_pred: np.ndarray,
                      name: str = "fig_per_class_f1") -> None:
    _, _, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(config.NUM_CLASSES)), zero_division=0)
    order = np.argsort(f1)
    fig, ax = plt.subplots(figsize=(3.6, 5.4))
    colors = [DARK if rank < 5 else "0.65" for rank in range(len(order))]
    ax.barh(np.arange(len(order)), f1[order], color=colors, height=0.72)
    ax.set_yticks(np.arange(len(order)))
    ax.set_yticklabels([config.CLASS_NAMES[i] for i in order], fontsize=7)
    ax.set_xlim(0.90, 1.002)
    ax.set_xlabel("F1 score")
    ax.set_title("Per-class F1 (test set)")
    ax.grid(axis="y", visible=False)
    for rank, i in enumerate(order[:5]):
        ax.text(f1[i] + 0.003, rank, f"{f1[i]:.2f}", va="center", fontsize=6.5)
    fig.tight_layout()
    save_figure(fig, name)


def plot_top_confusions(pairs: list[dict], name: str = "fig_confusions") -> None:
    pairs = pairs[:10][::-1]
    labels = [f"{p['true']} → {p['pred']}" for p in pairs]
    counts = [p["count"] for p in pairs]
    fig, ax = plt.subplots(figsize=(4.2, 3.1))
    ax.barh(np.arange(len(pairs)), counts, color=GREY, height=0.7)
    ax.set_yticks(np.arange(len(pairs)))
    ax.set_yticklabels(labels, fontsize=7.5)
    ax.set_xlabel("Misclassified test images")
    ax.set_title("Most frequent confusions")
    ax.grid(axis="y", visible=False)
    for i, count in enumerate(counts):
        ax.text(count + 0.2, i, str(count), va="center", fontsize=7)
    ax.set_xlim(0, max(counts) + 3)
    fig.tight_layout()
    save_figure(fig, name)


def plot_model_comparison(rows: list[dict], name: str = "fig_model_comparison") -> None:
    names = [r.get("model", r.get("name", "")) for r in rows]
    accs = np.array([r["accuracy"] for r in rows]) * 100
    lows = np.array([r["accuracy_ci95"][0] for r in rows]) * 100
    highs = np.array([r["accuracy_ci95"][1] for r in rows]) * 100
    err = np.vstack([accs - lows, highs - accs])
    fig, ax = plt.subplots(figsize=(5.4, 2.9))
    hatches = ["", "//", "..", "xx", "\\\\", "||"]
    shades = ["0.92", "0.78", "0.64", "0.50", "0.34", "0.16"]
    bars = ax.bar(np.arange(len(names)), accs, yerr=err, capsize=2.5,
                  color=shades[:len(names)], edgecolor="black", linewidth=0.6,
                  hatch=hatches[:len(names)], error_kw={"elinewidth": 0.7})
    ax.set_xticks(np.arange(len(names)))
    ax.set_xticklabels(names, rotation=20, ha="right")
    ax.set_ylim(75, 101.5)
    ax.set_ylabel("Test accuracy (%)")
    ax.set_title("Writer-independent test accuracy (95% Wilson CI)")
    for i, acc in enumerate(accs):
        ax.text(i, highs[i] + 0.45, f"{acc:.1f}", ha="center", va="bottom",
                fontsize=7.5, color="black")
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    save_figure(fig, name)


def plot_risk_coverage(curves: dict[str, dict], name: str = "fig_risk_coverage") -> None:
    fig, ax = plt.subplots(figsize=(4.2, 2.9))
    styles = [(DARK, "-"), (GREY, "--"), ("0.55", "-."), ("0.75", ":")]
    for (label, curve), (color, ls) in zip(curves.items(), styles):
        ax.plot(np.array(curve["coverage"]) * 100,
                np.array(curve["accuracy"]) * 100,
                color=color, ls=ls, lw=1.3, label=label)
    ax.set_xlabel("Coverage (% of test images accepted)")
    ax.set_ylabel("Accuracy on accepted images (%)")
    ax.set_title("Selective prediction")
    ax.legend(loc="lower right")
    ax.set_ylim(88, 100)
    fig.tight_layout()
    save_figure(fig, name)


def plot_misclassified(images: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray,
                       probs: np.ndarray, n: int = 12,
                       name: str = "fig_misclassified") -> None:
    wrong = np.flatnonzero(y_true != y_pred)
    wrong = wrong[np.argsort(-probs[wrong, y_pred[wrong]])][:n]
    fig, axes = plt.subplots(2, 6, figsize=(7.0, 2.9))
    for ax, idx in zip(axes.ravel(), wrong):
        ax.imshow(images[idx], cmap="gray", vmin=0, vmax=255)
        ax.set_title(f"{config.CLASS_NAMES[y_true[idx]]} → "
                     f"{config.CLASS_NAMES[y_pred[idx]]}\n"
                     f"p={probs[idx, y_pred[idx]]:.2f}", fontsize=7)
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        for spine in ax.spines.values():
            spine.set_linewidth(0.5)
    fig.subplots_adjust(wspace=0.12, hspace=0.65)
    save_figure(fig, name)
