"""Small artifact check used by ``make check``."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
expected = [
    "results/classical.json",
    "results/cnn.json",
    "results/analysis.json",
    "models/cnn_qalam.pt",
    "report/report.pdf",
    "presentation/slides.pdf",
    "notebooks/01_exploration.ipynb",
    "notebooks/02_results.ipynb",
]
for name in expected:
    path = ROOT / name
    if not path.exists():
        raise SystemExit(f"missing: {name}")
print("all expected artifacts exist")
analysis = json.loads((ROOT / "results/analysis.json").read_text())
print(f"CNN mean accuracy: {100*analysis['cnn_seed_accuracy_mean']:.2f}%")
print(f"best classical:     {100*analysis['best_classical_accuracy']:.2f}%")
print(f"gap:                {100*analysis['accuracy_gap']:.2f} points")
