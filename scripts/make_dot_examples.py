"""Generate a small 2x3 panel showing dot-defined letter families."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config, data, evaluate

names = ["beh", "teh", "theh", "sad", "dad", "sheen"]
classes = [config.CLASS_NAMES.index(n) for n in names]
arrays = data.load_ahcd()
x, y = arrays["x_train"], arrays["y_train"]

fig, axes = plt.subplots(2, 3, figsize=(3.8, 2.55))
for ax, name, cls in zip(axes.ravel(), names, classes):
    idx = np.flatnonzero(y == cls)[0]
    ax.imshow(x[idx], cmap="gray", vmin=0, vmax=255)
    ax.set_title(name, fontsize=9, pad=2)
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for spine in ax.spines.values():
        spine.set_linewidth(0.5)
        spine.set_color("0.55")
fig.subplots_adjust(wspace=0.06, hspace=0.16)
evaluate.save_figure(fig, "fig_dot_examples")
print("saved")
