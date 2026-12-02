"""Build and execute the two project notebooks."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
NB_DIR = ROOT / "notebooks"
NB_DIR.mkdir(exist_ok=True)
sys.path.insert(0, str(ROOT))


def setup_cell() -> str:
    return """from pathlib import Path
import os, sys, json
import numpy as np
import pandas as pd
from IPython.display import Image, Markdown, display

ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
from src import config
print('Working directory:', ROOT)"""


def build_exploration() -> Path:
    nb = nbf.v4.new_notebook()
    cells = [
        nbf.v4.new_markdown_cell(
            "# Machine Learning Project — Data exploration\n"
            "## Qalam: writer-independent Arabic handwritten character recognition\n\n"
            "This notebook looks at the AHCD images, the official writer-disjoint "
            "split, the cleaning step, and the normalisation used by every model. "
            "It runs in a few seconds and does not train anything."
        ),
        nbf.v4.new_code_cell(setup_cell()),
        nbf.v4.new_markdown_cell(
            "## 1. Load the official split\n\n"
            "The first script has already downloaded the CSV release and cached a "
            "compact `data/ahcd.npz`. The official training and test partitions "
            "are kept separate; the test writers are not in the training set."
        ),
        nbf.v4.new_code_cell(
            "from src import config, data\n"
            "arrays = data.load_ahcd()\n"
            "x_train, y_train = arrays['x_train'], arrays['y_train']\n"
            "x_test, y_test = arrays['x_test'], arrays['y_test']\n"
            "print('training images:', x_train.shape)\n"
            "print('test images:    ', x_test.shape)\n"
            "print('classes:        ', len(config.CLASS_NAMES))\n"
            "print('training per class:', np.bincount(y_train).min(), 'to', np.bincount(y_train).max())\n"
            "print('test per class:    ', np.bincount(y_test).min(), 'to', np.bincount(y_test).max())"
        ),
        nbf.v4.new_markdown_cell(
            "The release contains one completely black training image (index 6050, "
            "class *alef*). It was removed during preparation, so the training "
            "partition has 13,439 images instead of 13,440. No test image was "
            "changed."
        ),
        nbf.v4.new_code_cell(
            "stats = json.loads((config.RESULTS_DIR / 'dataset_stats.json').read_text())\n"
            "print(json.dumps({k: stats[k] for k in ['train_size', 'test_size', 'num_classes', 'train_duplicates', 'overlap_train_test', 'pixel_mean_0_1', 'pixel_std_0_1', 'ink_fraction']}, indent=2))"
        ),
        nbf.v4.new_markdown_cell(
            "## 2. What the characters look like\n\n"
            "One training example per class. The labels follow the dataset order: "
            "1 = alef, 2 = beh, ..., 28 = yeh."
        ),
        nbf.v4.new_code_cell("display(Image(filename='results/figures/fig_samples.png', width=900))"),
        nbf.v4.new_markdown_cell(
            "The pixel values are strongly bimodal: about 91% of the pixels are "
            "background and the ink is mostly saturated. That is why the network "
            "uses standardisation rather than a bare division by 255."
        ),
        nbf.v4.new_code_cell("display(Image(filename='results/figures/fig_intensity.png', width=450))"),
        nbf.v4.new_markdown_cell(
            "## 3. Geometric normalisation and augmentation\n\n"
            "The released crops are segmented but not aligned. We crop to the ink "
            "bounding box, scale the longest side to 24 pixels and centre the result "
            "on a 32x32 canvas. The same function is used for training, validation, "
            "test and the web demo."
        ),
        nbf.v4.new_code_cell("display(Image(filename='results/figures/fig_preprocessing.png', width=850))"),
        nbf.v4.new_code_cell("display(Image(filename='results/figures/fig_augmentation.png', width=950))"),
        nbf.v4.new_markdown_cell(
            "Only the CNN uses augmentation: rotations up to 8 degrees, shifts up "
            "to 8% of the image, scale 0.9-1.1 and shear up to 4 degrees. The "
            "transformations are deliberately gentle because the dots are part of "
            "the letter."
        ),
        nbf.v4.new_markdown_cell(
            "## 4. Validation split\n\n"
            "Every model is fitted on 12,095 images and tuned on 1,344 validation "
            "images. The official 3,360-image test set is writer-disjoint and is "
            "used only once, after all choices are made."
        ),
        nbf.v4.new_code_cell(
            "tr, va = data.stratified_train_val_indices(y_train)\n"
            "print('fit:', len(tr), 'validation:', len(va), 'test:', len(y_test))\n"
            "print('validation per class:', np.bincount(y_train[va]))"
        ),
        nbf.v4.new_markdown_cell(
            "The validation split shares writers with the training set (the dataset "
            "does not publish writer identities). Validation accuracy is therefore "
            "optimistic relative to the writer-disjoint test set; we use it only to "
            "rank configurations."
        ),
    ]
    nb["cells"] = cells
    path = NB_DIR / "01_exploration.ipynb"
    nbf.write(nb, path)
    return path


def build_results() -> Path:
    nb = nbf.v4.new_notebook()
    cells = [
        nbf.v4.new_markdown_cell(
            "# Machine Learning Project — Results\n"
            "## Qalam: writer-independent Arabic handwritten character recognition\n\n"
            "This notebook reads the saved predictions and displays the test "
            "results, the statistical tests, the error analysis, the selective-"
            "prediction table and the interpretability figures. It does not retrain "
            "anything."
        ),
        nbf.v4.new_code_cell(setup_cell()),
        nbf.v4.new_markdown_cell(
            "## 1. Test results on the writer-disjoint split\n\n"
            "The CNN row is the mean and standard deviation over seeds 42, 123 and "
            "2026. The other rows are the selected classical models."
        ),
        nbf.v4.new_code_cell(
            "classical = json.loads((config.RESULTS_DIR / 'classical.json').read_text())\n"
            "cnn = json.loads((config.RESULTS_DIR / 'cnn.json').read_text())\n"
            "analysis = json.loads((config.RESULTS_DIR / 'analysis.json').read_text())\n"
            "rows = []\n"
            "for key, label in [('logreg','Logistic Regression'), ('knn','k-NN'),\n"
            "                   ('svm','SVM (RBF)'), ('rf','Random Forest'), ('mlp','MLP')]:\n"
            "    m = classical[key]\n"
            "    rows.append({'Model': label, 'Accuracy (%)': 100*m['accuracy'],\n"
            "                 'Macro-F1': m['macro_f1'], 'Top-3 (%)': 100*m['top3_accuracy'],\n"
            "                 'Kappa': m['kappa'], 'Train (s)': m['fit_seconds'] + m['feature_seconds'],\n"
            "                 'Infer (ms)': m['inference_ms_per_image']})\n"
            "rows.append({'Model': 'CNN (mean of 3 seeds)', 'Accuracy (%)': 100*cnn['accuracy_mean'],\n"
            "             'Macro-F1': cnn['macro_f1'], 'Top-3 (%)': 100*cnn['top3_accuracy'],\n"
            "             'Kappa': cnn['kappa'], 'Train (s)': cnn['train_seconds'],\n"
            "             'Infer (ms)': cnn['inference_ms_per_image']})\n"
            "df = pd.DataFrame(rows).set_index('Model').round(3)\n"
            "display(df)"
        ),
        nbf.v4.new_code_cell("display(Image(filename='results/figures/fig_model_comparison.png', width=700))"),
        nbf.v4.new_markdown_cell(
            "The gap between the CNN mean and the best classical model is 6.54 "
            "percentage points. The paired bootstrap interval is 5.62 to 7.44. "
            "McNemar: the CNN is right on 234 images where the SVM is wrong, and "
            "the SVM is right on 15 where the CNN is wrong (p < 0.001)."
        ),
        nbf.v4.new_code_cell(
            "print('CNN mean: %.2f%% +/- %.2f' % (100*cnn['accuracy_mean'], 100*cnn['accuracy_std']))\n"
            "print('Best classical (%s): %.2f%%' % (analysis['best_classical'], 100*analysis['best_classical_accuracy']))\n"
            "print('Gap: %.2f points, 95%% CI %.2f to %.2f' % (100*analysis['accuracy_gap'], 100*analysis['accuracy_gap_ci95'][0], 100*analysis['accuracy_gap_ci95'][1]))\n"
            "print('McNemar:', analysis['mcnemar'])"
        ),
        nbf.v4.new_markdown_cell(
            "## 2. Where the errors are\n\n"
            "The CNN makes 64 errors. 24 of them (37.5%) stay inside a dot family, "
            "whereas random errors would fall inside a family only about 5.9% of the "
            "time. The weakest classes are zay and thal."
        ),
        nbf.v4.new_code_cell("display(Image(filename='results/figures/fig_confusion.png', width=650))"),
        nbf.v4.new_code_cell("display(Image(filename='results/figures/fig_per_class_f1.png', width=400))"),
        nbf.v4.new_code_cell("display(Image(filename='results/figures/fig_confusions.png', width=520))"),
        nbf.v4.new_code_cell(
            "dot = pd.DataFrame(analysis['dot_groups']).T\n"
            "dot.index = ['LogReg','k-NN','SVM','RF','MLP','CNN']\n"
            "dot['within_share'] = (100*dot['within_share']).round(1)\n"
            "display(dot[['errors','within_dot_group','across_groups','within_share']])"
        ),
        nbf.v4.new_markdown_cell(
            "## 3. Selective prediction\n\n"
            "Confidence is the margin between the top two class scores. At 90% "
            "coverage the CNN's accepted predictions are 99.44% correct; at 80% they "
            "are 99.70% correct. The SVM's margins are poorly calibrated, which is a "
            "useful reminder that accuracy and confidence are different skills."
        ),
        nbf.v4.new_code_cell(
            "sel = analysis['selective']\n"
            "rows = []\n"
            "for key, label in [('logreg','LogReg'),('knn','k-NN'),('svm','SVM'),('rf','RF'),('mlp','MLP'),('cnn','CNN')]:\n"
            "    s = sel[key]\n"
            "    rows.append({'Model': label, 'AURC (%)': 100*s['aurc'],\n"
            "                 'Acc@100': 100*s['accuracy_at']['100'],\n"
            "                 'Acc@95': 100*s['accuracy_at']['95'],\n"
            "                 'Acc@90': 100*s['accuracy_at']['90'],\n"
            "                 'Acc@80': 100*s['accuracy_at']['80']})\n"
            "display(pd.DataFrame(rows).set_index('Model').round(2))"
        ),
        nbf.v4.new_code_cell("display(Image(filename='results/figures/fig_risk_coverage.png', width=520))"),
        nbf.v4.new_markdown_cell(
            "## 4. Interpretability\n\n"
            "Grad-CAM shows that the correct examples use the dots and the loop, "
            "while the confident errors attend to the shared skeleton. The t-SNE "
            "projection shows that the penultimate representation is class-"
            "structured."
        ),
        nbf.v4.new_code_cell("display(Image(filename='results/figures/fig_gradcam.png', width=950))"),
        nbf.v4.new_code_cell("display(Image(filename='results/figures/fig_tsne.png', width=520))"),
        nbf.v4.new_markdown_cell(
            "## 5. Demo\n\n"
            "The Streamlit app uses the same checkpoint and the same normalisation. "
            "Run `streamlit run app/app.py`; the screenshot below shows a real test "
            "image classified as alef with p = 0.97."
        ),
        nbf.v4.new_code_cell("display(Image(filename='results/figures/fig_demo.png', width=750))"),
        nbf.v4.new_markdown_cell(
            "## Summary\n\n"
            "- CNN: **98.12% ± 0.03** writer-independent test accuracy, **99.82%** top-3.\n"
            "- Best classical: RBF SVM at **91.58%**.\n"
            "- 37.5% of CNN errors stay inside a dot family (chance 5.9%).\n"
            "- At 90% coverage the CNN is **99.44%** accurate on accepted images.\n"
            "- The report and slides contain the full analysis; the code is in `src/` "
            "and `scripts/`."
        ),
    ]
    nb["cells"] = cells
    path = NB_DIR / "02_results.ipynb"
    nbf.write(nb, path)
    return path


def execute(path: Path) -> None:
    nb = nbf.read(path, as_version=4)
    client = NotebookClient(nb, timeout=600, kernel_name="cs435project",
                            resources={"metadata": {"path": str(path.parent)}})
    client.execute()
    nbf.write(nb, path)
    print("executed", path)


if __name__ == "__main__":
    p1 = build_exploration()
    p2 = build_results()
    execute(p1)
    execute(p2)
