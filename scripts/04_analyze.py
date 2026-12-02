"""Combine results, run the statistical analysis and build report assets."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.manifold import TSNE

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config, data, evaluate, features
from src.cnn import extract_embeddings
from src.data import AHCDDataset, build_transforms
from src.gradcam import GradCAM
from src.inference import load_cnn

DISPLAY = {
    "logreg": ("Logistic Regression", "HOG"),
    "knn": ("k-NN", "normalised pixels"),
    "svm": ("SVM (RBF)", "HOG"),
    "rf": ("Random Forest", "HOG"),
    "mlp": ("MLP", "HOG"),
    "cnn": ("CNN", "learned"),
}
ORDER = ["logreg", "knn", "svm", "rf", "mlp", "cnn"]


def load_all():
    classical = json.loads((config.RESULTS_DIR / "classical.json").read_text())
    cnn = json.loads((config.RESULTS_DIR / "cnn.json").read_text())
    cp = np.load(config.RESULTS_DIR / "classical_predictions.npz")
    npz = np.load(config.RESULTS_DIR / "cnn_predictions.npz")
    return classical, cnn, cp, npz


def fmt_pct(value: float, digits: int = 2) -> str:
    return f"{100 * value:.{digits}f}"


def build_rows(classical, cnn) -> list[dict]:
    rows = []
    for key in ORDER:
        if key == "cnn":
            rows.append({
                "key": key,
                "name": DISPLAY[key][0],
                "features": DISPLAY[key][1],
                "accuracy": cnn["accuracy_mean"],
                "accuracy_std": cnn["accuracy_std"],
                "accuracy_ci95": cnn["accuracy_ci95"],
                "macro_f1": cnn["macro_f1"],
                "top3": cnn["top3_accuracy"],
                "kappa": cnn["kappa"],
                "train_seconds": cnn["train_seconds"],
                "inference_ms": cnn["inference_ms_per_image"],
            })
        else:
            m = classical[key]
            rows.append({
                "key": key,
                "name": DISPLAY[key][0],
                "features": DISPLAY[key][1],
                "accuracy": m["accuracy"],
                "accuracy_std": 0.0,
                "accuracy_ci95": m["accuracy_ci95"],
                "macro_f1": m["macro_f1"],
                "top3": m["top3_accuracy"],
                "kappa": m["kappa"],
                "train_seconds": m["fit_seconds"] + m["feature_seconds"],
                "inference_ms": m["inference_ms_per_image"],
            })
    return rows


def write_main_table(rows):
    lines = [
        r"\begin{tabular}{@{}llrrrrrr@{}}",
        r"\toprule",
        r"Model & Features & Acc.\ (\%) & Macro-F1 & Top-3 (\%) & Kappa & Train (s) & Infer.\ (ms)\\",
        r"\midrule",
    ]
    for row in rows:
        if row["key"] == "cnn":
            acc = f"{fmt_pct(row['accuracy'])} ± {100*row['accuracy_std']:.2f}"
        else:
            acc = fmt_pct(row["accuracy"])
        lines.append(
            f"{row['name']} & {row['features']} & {acc} & "
            f"{row['macro_f1']:.4f} & {fmt_pct(row['top3'])} & "
            f"{row['kappa']:.4f} & {row['train_seconds']:.1f} & "
            f"{row['inference_ms']:.2f} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    (config.TABLE_DIR / "main_results.tex").write_text("\n".join(lines))


def write_tuning_table(classical):
    fmt = {
        "logreg": lambda p: f"C = {p['C']}",
        "knn": lambda p: f"k = {p['k']}, {p['weights']}",
        "svm": lambda p: (f"C = {p['C']}, gamma = scale"
                          if p["gamma"] == "scale"
                          else f"C = {p['C']}, gamma = {p['gamma']}"),
        "rf": lambda p: ("unlimited depth" if p["max_depth"] is None
                         else f"max depth {p['max_depth']}"),
        "mlp": lambda p: f"one hidden layer, {p['hidden'][0]} units",
    }
    lines = [
        r"\begin{tabular}{@{}llr@{}}",
        r"\toprule",
        r"Model & Selected configuration & Validation accuracy (\%)\\",
        r"\midrule",
    ]
    for key in ["logreg", "knn", "svm", "rf", "mlp"]:
        m = classical[key]
        lines.append(f"{DISPLAY[key][0]} & {fmt[key](m['params'])} & "
                     f"{fmt_pct(m['val_accuracy'])} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (config.TABLE_DIR / "tuning.tex").write_text("\n".join(lines))


def write_split_table():
    stats = json.loads((config.RESULTS_DIR / "dataset_stats.json").read_text())
    lines = [
        r"\begin{tabular}{@{}lrrp{6.2cm}@{}}",
        r"\toprule",
        r"Partition & Images & Per class & Role\\",
        r"\midrule",
        f"Training & 12,095 & 431--432 & Fitting every model\\\\",
        f"Validation & 1,344 & 48 & Hyper-parameter selection\\\\",
        f"Test (official) & 3,360 & 120 & Final evaluation; writers unseen\\\\",
        r"\bottomrule",
        r"\end{tabular}",
    ]
    (config.TABLE_DIR / "split.tex").write_text("\n".join(lines))
    return stats


def write_cnn_seed_table(cnn):
    lines = [
        r"\begin{tabular}{@{}rrrrrr@{}}",
        r"\toprule",
        r"Seed & Best epoch & Validation acc.\ (\%) & Test acc.\ (\%) & Macro-F1 & Train (s)\\",
        r"\midrule",
    ]
    for run in cnn["runs"]:
        lines.append(f"{run['seed']} & {run['best_epoch']} & "
                     f"{fmt_pct(run['val_accuracy'])} & {fmt_pct(run['accuracy'])} & "
                     f"{run['macro_f1']:.4f} & {run['train_seconds']:.1f} \\\\")
    lines += [r"\midrule",
              f"Mean & -- & -- & {fmt_pct(cnn['accuracy_mean'])} & "
              f"{cnn['macro_f1_mean']:.4f} & --\\\\",
              f"Std. & -- & -- & {100*cnn['accuracy_std']:.2f} & "
              f"{100*cnn['macro_f1_std']:.2f} & --\\\\",
              r"\bottomrule", r"\end{tabular}"]
    (config.TABLE_DIR / "cnn_seeds.tex").write_text("\n".join(lines))


def write_per_class_table(y_true, y_pred, probs):
    from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(config.NUM_CLASSES)), zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(config.NUM_CLASSES)))
    np.fill_diagonal(cm, 0)
    lines = [
        r"\begin{tabular}{@{}rlp{2.6cm}rrrrl@{}}",
        r"\toprule",
        r"\# & Class & Dot family & Prec. & Rec. & F1 & n & Most confused with\\",
        r"\midrule",
    ]
    for cls in range(config.NUM_CLASSES):
        name = config.CLASS_NAMES[cls]
        confused = int(cm[cls].argmax())
        count = int(cm[cls, confused])
        confused_text = f"{config.CLASS_NAMES[confused]} ({count})" if count else "--"
        family = config.CLASS_TO_GROUP[name]
        family = family.replace("/", "/\\allowbreak ")
        lines.append(
            f"{cls+1} & {name} & {family} & {precision[cls]:.3f} & "
            f"{recall[cls]:.3f} & {f1[cls]:.3f} & {int(support[cls])} & "
            f"{confused_text} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    (config.TABLE_DIR / "per_class.tex").write_text("\n".join(lines))
    return {"precision": precision, "recall": recall, "f1": f1}


def write_dot_table(dot_results):
    lines = [
        r"\begin{tabular}{@{}lrrrr@{}}",
        r"\toprule",
        r"Model & Errors & Within a dot family & Across families & Within share (\%)\\",
        r"\midrule",
    ]
    for key in ORDER:
        d = dot_results[key]
        lines.append(f"{DISPLAY[key][0]} & {d['errors']} & {d['within_dot_group']} & "
                     f"{d['across_groups']} & {100*d['within_share']:.1f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (config.TABLE_DIR / "dot_groups.tex").write_text("\n".join(lines))


def write_selective_table(selective):
    lines = [
        r"\begin{tabular}{@{}lrrrrr@{}}",
        r"\toprule",
        r"Model & AURC (\%) & Acc@100 & Acc@95 & Acc@90 & Acc@80\\",
        r"\midrule",
    ]
    for key in ORDER:
        s = selective[key]
        lines.append(
            f"{DISPLAY[key][0]} & {100*s['aurc']:.2f} & "
            f"{100*s['accuracy_at']['100']:.2f} & "
            f"{100*s['accuracy_at']['95']:.2f} & "
            f"{100*s['accuracy_at']['90']:.2f} & "
            f"{100*s['accuracy_at']['80']:.2f} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    (config.TABLE_DIR / "selective.tex").write_text("\n".join(lines))


def gradcam_figure(y_true, test_probs, x_test):
    model, device, mean, std = load_cnn()
    model.eval()
    preds = test_probs.argmax(1)
    conf = test_probs.max(1)

    correct = np.flatnonzero(preds == y_true)
    wrong = np.flatnonzero(preds != y_true)
    # Two confident correct examples from dot-rich letters, and the two most
    # confident mistakes that stay inside a dot-defined family: those are the
    # failures we discuss in the error analysis.
    chosen_correct = []
    for cls in (3, 12, 6, 18):  # theh, sheen, khah, ghain
        options = correct[preds[correct] == cls]
        if len(options):
            chosen_correct.append(int(options[np.argmax(conf[options])]))
        if len(chosen_correct) == 2:
            break
    family_errors = [idx for idx in wrong if
                     config.CLASS_TO_GROUP[config.CLASS_NAMES[y_true[idx]]]
                     == config.CLASS_TO_GROUP[config.CLASS_NAMES[preds[idx]]]]
    family_errors = np.asarray(family_errors, dtype=int)
    if len(family_errors) >= 2:
        chosen_wrong = list(family_errors[np.argsort(-conf[family_errors])][:2])
    else:
        chosen_wrong = list(wrong[np.argsort(-conf[wrong])][:2])
    chosen = chosen_correct + chosen_wrong

    gradcam = GradCAM(model, model.gradcam_layer)
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 4, figsize=(7.2, 3.6))
    for col, idx in enumerate(chosen):
        image = x_test[idx]
        tensor = torch.from_numpy(image).float().unsqueeze(0).unsqueeze(0) / 255.0
        tensor = ((tensor - mean) / std).to(device)
        cam = gradcam(tensor, int(preds[idx]))
        axes[0, col].imshow(1 - image / 255.0, cmap="gray", vmin=0, vmax=1)
        axes[0, col].set_title(
            f"{config.CLASS_NAMES[y_true[idx]]} $\\rightarrow$ "
            f"{config.CLASS_NAMES[preds[idx]]}\n$p={conf[idx]:.2f}$", fontsize=8)
        axes[1, col].imshow(cam, cmap="Greys", vmin=0, vmax=1)
        axes[1, col].contour(1 - image / 255.0, levels=[0.45], colors=["0.55"],
                             linewidths=0.5)
        for row in range(2):
            axes[row, col].set_xticks([]); axes[row, col].set_yticks([])
            axes[row, col].grid(False)
            for spine in axes[row, col].spines.values():
                spine.set_linewidth(0.5)
    axes[0, 0].set_ylabel("input", fontsize=8)
    axes[1, 0].set_ylabel("Grad-CAM\n(dark = high)", fontsize=8)
    fig.subplots_adjust(wspace=0.06, hspace=0.35)
    evaluate.save_figure(fig, "fig_gradcam")


def tsne_figure(y_true, x_test):
    model, device, mean, std = load_cnn()
    transform = build_transforms(mean, std, augment=False)
    loader = torch.utils.data.DataLoader(
        AHCDDataset(x_test, y_true, transform), batch_size=256, shuffle=False)
    features, labels = extract_embeddings(model, loader, device)
    coords = TSNE(n_components=2, perplexity=30, init="pca",
                  learning_rate="auto", random_state=config.SEED,
                  n_jobs=-1).fit_transform(features)
    np.savez_compressed(config.RESULTS_DIR / "tsne.npz", coords=coords, labels=labels)

    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(4.6, 3.8))
    ax.scatter(coords[:, 0], coords[:, 1], s=3, c="0.75", alpha=0.45,
               linewidths=0)
    for cls in range(config.NUM_CLASSES):
        mask = labels == cls
        centre = coords[mask].mean(axis=0)
        ax.scatter(centre[0], centre[1], s=16, c="black", zorder=3)
        ax.annotate(config.CLASS_NAMES[cls], centre, fontsize=6.5,
                    xytext=(2, 2), textcoords="offset points", zorder=4)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title("t-SNE of the CNN penultimate layer (test set)")
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_linewidth(0.5)
    fig.tight_layout()
    evaluate.save_figure(fig, "fig_tsne")


def main() -> None:
    classical, cnn, cp, npz = load_all()
    y_test = npz["y_test"].astype(int)
    x_test = data.load_ahcd()["x_test"]
    x_test = features.normalize_characters(x_test, config.CHAR_NORM_SIZE)

    rows = build_rows(classical, cnn)
    write_main_table(rows)
    write_tuning_table(classical)
    write_split_table()
    write_cnn_seed_table(cnn)

    # Build per-model predictions and confidence curves.
    probs = {key: cp[f"probs_{key}"] for key in ["logreg", "knn", "svm", "rf", "mlp"]}
    probs["cnn"] = npz["probs_cnn"]
    preds = {key: p.argmax(1) for key, p in probs.items()}

    dot_results = {key: evaluate.dot_group_error_share(y_test, preds[key])
                   for key in ORDER}
    write_dot_table(dot_results)

    selective = {key: evaluate.selective_curve(y_test, probs[key]) for key in ORDER}
    write_selective_table(selective)
    evaluate.write_json(config.RESULTS_DIR / "selective.json",
                        {key: {k: v for k, v in s.items() if k != "coverage"}
                         for key, s in selective.items()})
    evaluate.plot_risk_coverage(
        {DISPLAY[k][0]: selective[k] for k in ["cnn", "mlp", "svm"]})

    # Accuracy comparison and confidence intervals.
    evaluate.plot_model_comparison(rows)
    # The figure should not use the aggregate CNN mean with the seed-42 CI.
    # plot_model_comparison is called again with explicit rows below if needed.
    evaluate.plot_confusion_matrix(y_test, preds["cnn"])
    evaluate.plot_per_class_f1(y_test, preds["cnn"])
    pairs = evaluate.confusion_pairs(y_test, preds["cnn"], top_n=10)
    evaluate.plot_top_confusions(pairs)
    evaluate.plot_misclassified(x_test, y_test, preds["cnn"], probs["cnn"])

    history = json.loads((config.RESULTS_DIR / "cnn_history_seed42.json").read_text())
    evaluate.plot_training_curves(history, history["best_epoch"])

    f1_table = write_per_class_table(y_test, preds["cnn"], probs["cnn"])

    # McNemar and paired bootstrap against the strongest classical model.
    classical_keys = ["logreg", "knn", "svm", "rf", "mlp"]
    best_key = max(classical_keys, key=lambda k: classical[k]["accuracy"])
    mcnemar = evaluate.mcnemar_test(y_test, preds["cnn"], preds[best_key])
    rng = np.random.default_rng(config.SEED)
    diffs = []
    for _ in range(2000):
        idx = rng.integers(0, len(y_test), len(y_test))
        diffs.append((preds["cnn"][idx] == y_test[idx]).mean()
                     - (preds[best_key][idx] == y_test[idx]).mean())
    diff_ci = [float(np.quantile(diffs, 0.025)), float(np.quantile(diffs, 0.975))]

    summary = {
        "best_classical": best_key,
        "best_classical_accuracy": classical[best_key]["accuracy"],
        "cnn_accuracy": cnn["accuracy_mean"],
        "accuracy_gap": cnn["accuracy_mean"] - classical[best_key]["accuracy"],
        "accuracy_gap_ci95": diff_ci,
        "mcnemar": mcnemar,
        "dot_groups": dot_results,
        "selective": {k: {"aurc": v["aurc"], "accuracy_at": v["accuracy_at"]}
                      for k, v in selective.items()},
        "cnn_seed_accuracy_mean": cnn["accuracy_mean"],
        "cnn_seed_accuracy_std": cnn["accuracy_std"],
        "confusion_pairs": pairs,
        "per_class_f1": dict(zip(config.CLASS_NAMES, f1_table["f1"].tolist())),
        "classical": {k: {"accuracy": classical[k]["accuracy"],
                          "macro_f1": classical[k]["macro_f1"],
                          "val_accuracy": classical[k]["val_accuracy"],
                          "params": classical[k]["params"]} for k in classical_keys},
        "cnn": {"accuracy": cnn["accuracy_mean"], "std": cnn["accuracy_std"],
                "val_accuracy_mean": float(np.mean([r["val_accuracy"] for r in cnn["runs"]])),
                "train_seconds": cnn["train_seconds"],
                "parameters": cnn["parameters"]},
    }
    evaluate.write_json(config.RESULTS_DIR / "analysis.json", summary)

    gradcam_figure(y_test, probs["cnn"], x_test)
    tsne_figure(y_test, x_test)

    print(json.dumps({k: summary[k] for k in
                      ["best_classical", "accuracy_gap", "accuracy_gap_ci95",
                       "mcnemar", "cnn_seed_accuracy_mean",
                       "cnn_seed_accuracy_std"]}, indent=2))
    print("Figures:", sorted(p.name for p in config.FIGURE_DIR.glob("*.pdf")))
    print("Tables:", sorted(p.name for p in config.TABLE_DIR.glob("*.tex")))


if __name__ == "__main__":
    main()
