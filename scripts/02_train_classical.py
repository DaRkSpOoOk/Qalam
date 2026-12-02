"""Train and tune the five classical pipelines.

Protocol
--------
* The official 13,439-image training partition is split 90/10 into
  train (12,095) and validation (1,344), stratified by class.
* Every hyper-parameter configuration is fitted on the training part and
  scored on the validation part.  The best configuration is kept.
* The official 3,360-image writer-disjoint test set is touched once, after
  model selection, and never used for tuning.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config, data, evaluate, features

MODEL_LABELS = {
    "logreg": "Logistic Regression",
    "knn": "k-NN",
    "svm": "SVM (RBF)",
    "rf": "Random Forest",
    "mlp": "MLP",
}


def make_model(name: str, params: dict):
    if name == "logreg":
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(C=params["C"], max_iter=3000,
                               solver="lbfgs", random_state=config.SEED),
        )
    if name == "knn":
        return KNeighborsClassifier(
            n_neighbors=params["k"], weights=params["weights"],
            algorithm="brute", n_jobs=-1,
        )
    if name == "svm":
        return make_pipeline(
            StandardScaler(),
            SVC(C=params["C"], gamma=params["gamma"], kernel="rbf",
                cache_size=2000, decision_function_shape="ovr",
                random_state=config.SEED),
        )
    if name == "rf":
        return RandomForestClassifier(
            n_estimators=500, max_depth=params["max_depth"],
            max_features="sqrt", n_jobs=-1, random_state=config.SEED,
        )
    if name == "mlp":
        return make_pipeline(
            StandardScaler(),
            MLPClassifier(
                hidden_layer_sizes=params["hidden"],
                alpha=1e-4, batch_size=128, learning_rate_init=1e-3,
                max_iter=150, early_stopping=True, n_iter_no_change=10,
                validation_fraction=0.1, random_state=config.SEED,
            ),
        )
    raise ValueError(name)


def softmax(scores: np.ndarray) -> np.ndarray:
    scores = scores - scores.max(axis=1, keepdims=True)
    exp = np.exp(scores)
    return exp / exp.sum(axis=1, keepdims=True)


def predict_scores(model, x: np.ndarray) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        return model.predict_proba(x)
    scores = model.decision_function(x)
    return softmax(scores * 2.0)  # margin scaling keeps top-3 meaningful


def tune(name: str, grid: list[dict], x_tr, y_tr, x_val, y_val) -> tuple[dict, list[dict]]:
    rows, best, best_key = [], None, (-1.0, -1.0)
    for params in grid:
        started = time.perf_counter()
        model = make_model(name, params)
        model.fit(x_tr, y_tr)
        fit_time = time.perf_counter() - started
        pred = model.predict(x_val)
        acc = float(accuracy_score(y_val, pred))
        macro_f1 = float(f1_score(y_val, pred, average="macro", zero_division=0))
        rows.append({"params": params, "val_accuracy": acc,
                     "val_macro_f1": macro_f1, "fit_seconds": fit_time})
        print(f"  {params} -> val acc {acc:.4f} f1 {macro_f1:.4f} ({fit_time:.1f}s)",
              flush=True)
        if (acc, macro_f1) > best_key:
            best_key = (acc, macro_f1)
            best = {"params": params, "model": model,
                    "val_accuracy": acc, "val_macro_f1": macro_f1,
                    "fit_seconds": fit_time}
    return best, rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true",
                        help="smaller grids for a smoke test")
    args = parser.parse_args()

    x_tr, y_tr, x_val, y_val, x_test, y_test = data.get_flat_split()
    print(f"train {x_tr.shape} val {x_val.shape} test {x_test.shape}")

    # Standard character normalisation for the hand-crafted pipelines:
    # crop to the ink, rescale and centre.  Without this step HOG+SVM is
    # far below its potential because the released crops vary in position
    # and scale.
    x_tr = features.normalize_characters(x_tr)
    x_val = features.normalize_characters(x_val)
    x_test = features.normalize_characters(x_test)

    started = time.perf_counter()
    hog_tr = features.hog_features(x_tr)
    hog_val = features.hog_features(x_val)
    hog_test = features.hog_features(x_test)
    hog_seconds = time.perf_counter() - started
    raw_tr = features.flatten_pixels(x_tr)
    raw_val = features.flatten_pixels(x_val)
    raw_test = features.flatten_pixels(x_test)
    print(f"HOG {hog_tr.shape[1]}-d, extraction {hog_seconds:.1f}s")

    grids = {
        "logreg": [{"C": c} for c in ([0.01, 0.1] if args.quick else [0.01, 0.1, 1.0])],
        "knn": [{"k": k, "weights": w}
                for k in ([3, 5] if args.quick else [1, 3, 5, 7])
                for w in (["uniform"] if args.quick else ["uniform", "distance"])],
        "svm": [{"C": c, "gamma": "scale"}
                for c in ([10.0] if args.quick else [10.0, 100.0])],
        "rf": [{"max_depth": None}] if args.quick else [{"max_depth": None}, {"max_depth": 30}],
        "mlp": [{"hidden": (256,)}] if args.quick else [{"hidden": (256,)}, {"hidden": (512,)}],
    }
    feature_sets = {
        "logreg": (hog_tr, hog_val, hog_test),
        "knn": (raw_tr, raw_val, raw_test),
        "svm": (hog_tr, hog_val, hog_test),
        "rf": (hog_tr, hog_val, hog_test),
        "mlp": (hog_tr, hog_val, hog_test),
    }

    results, tuning_rows, predictions = {}, {}, {}
    predictions["y_val"] = y_val
    predictions["y_test"] = y_test

    for name, grid in grids.items():
        print(f"\n=== {MODEL_LABELS[name]} ({len(grid)} configurations)")
        f_tr, f_val, f_test = feature_sets[name]
        best, rows = tune(name, grid, f_tr, y_tr, f_val, y_val)
        tuning_rows[name] = rows

        # The selected model was fitted on the training partition only.
        model = best["model"]
        t0 = time.perf_counter()
        probs = predict_scores(model, f_test)
        inference_seconds = time.perf_counter() - t0
        pred = probs.argmax(axis=1)
        metrics = evaluate.compute_metrics(y_test, pred, probs)
        metrics.update({
            "model": MODEL_LABELS[name],
            "key": name,
            "features": "normalised pixels" if name == "knn" else "HOG",
            "params": best["params"],
            "val_accuracy": best["val_accuracy"],
            "val_macro_f1": best["val_macro_f1"],
            "fit_seconds": best["fit_seconds"],
            "feature_seconds": hog_seconds if name != "knn" else 0.0,
            "inference_seconds": inference_seconds,
            "inference_ms_per_image": 1000 * inference_seconds / len(y_test),
        })
        results[name] = metrics
        predictions[f"probs_{name}"] = probs
        print(f"TEST {MODEL_LABELS[name]}: acc {metrics['accuracy']:.4f} "
              f"macro-F1 {metrics['macro_f1']:.4f} top-3 {metrics['top3_accuracy']:.4f}")

    evaluate.write_json(config.RESULTS_DIR / "classical.json", results)
    evaluate.write_json(config.RESULTS_DIR / "classical_tuning.json", tuning_rows)
    np.savez_compressed(config.RESULTS_DIR / "classical_predictions.npz", **predictions)
    print("\nSaved results/classical.json and results/classical_predictions.npz")


if __name__ == "__main__":
    main()
