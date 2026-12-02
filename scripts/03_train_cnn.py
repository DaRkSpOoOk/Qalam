"""Train the CNN on the writer-disjoint AHCD split.

Three seeds are used to report a mean and standard deviation.  Each run
keeps the same training/validation split; only weight initialisation and
augmentation randomness change.  The seed-42 model is saved for the demo
and for the Grad-CAM analysis.
"""

from __future__ import annotations

import argparse
import sys
import time

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config, data, evaluate
from src.cnn import count_parameters, evaluate as evaluate_model
from src.cnn import train_model

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def inference_latency(model, loader, device, max_batches: int = 10) -> float:
    """Median milliseconds per image with batch size 1 (UI-like setting)."""
    model.eval()
    times = []
    count = 0
    with torch.no_grad():
        for images, _ in loader:
            for image in images:
                image = image.unsqueeze(0).to(device)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                start = time.perf_counter()
                model(image)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                times.append((time.perf_counter() - start) * 1000)
                count += 1
                if count >= 100:
                    break
            if count >= 100:
                break
    return float(np.median(times))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 2026])
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--target-size", type=int, default=config.CHAR_NORM_SIZE,
                        help="longest side of the normalised character in pixels")
    args = parser.parse_args()

    print(f"Device: {DEVICE} ({torch.cuda.get_device_name(0) if DEVICE.type == 'cuda' else 'CPU'})")
    torch.backends.cudnn.benchmark = True

    loaders, (train_idx, val_idx), stats = data.make_loaders(
        batch_size=128, num_workers=4, seed=config.SEED,
        normalize=True, target_size=args.target_size)
    print(f"train {len(train_idx)} val {len(val_idx)} test {len(loaders['test'].dataset)}")
    print(f"pixel mean={stats['mean']:.5f} std={stats['std']:.5f}")

    criterion = nn.CrossEntropyLoss()
    all_results, predictions = [], {"y_test": loaders["test"].dataset.labels}
    best_model = None
    best_history = None
    best_epoch = None

    for seed in args.seeds:
        print(f"\n===== seed {seed} =====")
        started = time.perf_counter()
        model, history, epoch = train_model(
            loaders["train"], loaders["val"], epochs=args.epochs,
            patience=args.patience, seed=seed, device=DEVICE,
        )
        train_seconds = time.perf_counter() - started

        val_loss, val_acc, val_probs, val_y = evaluate_model(
            model, loaders["val"], DEVICE, criterion)
        test_loss, test_acc, test_probs, test_y = evaluate_model(
            model, loaders["test"], DEVICE, criterion)
        metrics = evaluate.compute_metrics(test_y, test_probs.argmax(1), test_probs)
        metrics.update({
            "model": "CNN", "key": "cnn", "seed": seed,
            "val_accuracy": float(val_acc), "val_loss": float(val_loss),
            "best_epoch": int(epoch), "train_seconds": train_seconds,
            "parameters": count_parameters(model),
            "inference_ms_per_image": inference_latency(model, loaders["test"], DEVICE),
        })
        all_results.append(metrics)
        predictions[f"probs_cnn_seed{seed}"] = test_probs
        print(f"seed {seed}: val {val_acc:.4f} | TEST acc {test_acc:.4f} "
              f"macro-F1 {metrics['macro_f1']:.4f} top-3 {metrics['top3_accuracy']:.4f} "
              f"({train_seconds / 60:.1f} min)")

        if seed == config.SEED:
            best_model = model
            best_history = history
            best_epoch = epoch
            predictions["probs_cnn"] = test_probs
            predictions["pred_cnn"] = test_probs.argmax(1)
            predictions["y_val"] = val_y
            predictions["probs_val_cnn"] = val_probs

    accs = np.array([r["accuracy"] for r in all_results])
    f1s = np.array([r["macro_f1"] for r in all_results])
    summary = {
        "runs": all_results,
        "accuracy_mean": float(accs.mean()),
        "accuracy_std": float(accs.std(ddof=1)) if len(accs) > 1 else 0.0,
        "macro_f1_mean": float(f1s.mean()),
        "macro_f1_std": float(f1s.std(ddof=1)) if len(f1s) > 1 else 0.0,
        "seed": config.SEED,
        "best_epoch": int(best_epoch),
    }
    # The comparison table uses the seed-42 model's predictions; the
    # mean/std across seeds is reported alongside.
    primary = next(r for r in all_results if r["seed"] == config.SEED)
    summary.update({k: primary[k] for k in
                    ("accuracy", "macro_precision", "macro_recall", "macro_f1",
                     "weighted_f1", "kappa", "top3_accuracy", "accuracy_ci95",
                     "per_class", "n", "parameters", "inference_ms_per_image")})
    summary["train_seconds"] = primary["train_seconds"]

    evaluate.write_json(config.RESULTS_DIR / "cnn.json", summary)
    evaluate.write_json(config.RESULTS_DIR / "cnn_history_seed42.json", best_history)
    np.savez_compressed(config.RESULTS_DIR / "cnn_predictions.npz", **predictions)

    checkpoint = {
        "state_dict": best_model.state_dict(),
        "class_names": config.CLASS_NAMES,
        "mean": stats["mean"],
        "std": stats["std"],
        "seed": config.SEED,
        "target_size": args.target_size,
        "normalize": True,
        "test_metrics": primary,
    }
    torch.save(checkpoint, config.MODEL_DIR / "cnn_qalam.pt")
    print(f"\nSaved model to {config.MODEL_DIR / 'cnn_qalam.pt'}")
    print(f"CNN accuracy {summary['accuracy_mean']:.4f} ± {summary['accuracy_std']:.4f} "
          f"over {len(accs)} seeds")


if __name__ == "__main__":
    main()
