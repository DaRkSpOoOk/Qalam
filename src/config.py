"""Project-wide constants and paths.

The project studies writer-independent recognition of isolated Arabic
handwritten characters on the AHCD dataset (El-Sawy et al., 2017).
"""

from __future__ import annotations

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
RESULTS_DIR = ROOT / "results"
FIGURE_DIR = RESULTS_DIR / "figures"
TABLE_DIR = RESULTS_DIR / "tables"
MODEL_DIR = ROOT / "models"

for _p in (DATA_DIR, RAW_DIR, RESULTS_DIR, FIGURE_DIR, TABLE_DIR, MODEL_DIR):
    _p.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
SEED = 42
VAL_FRACTION = 0.10
CHAR_NORM_SIZE = 24  # longest side of the ink after character normalisation

# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
CLASS_NAMES = [
    "alef", "beh", "teh", "theh", "jeem", "hah", "khah",
    "dal", "thal", "reh", "zay", "seen", "sheen", "sad",
    "dad", "tah", "zah", "ain", "ghain", "feh", "qaf",
    "kaf", "lam", "meem", "noon", "heh", "waw", "yeh",
]
CLASS_NAMES_AR = [
    "أ", "ب", "ت", "ث", "ج", "ح", "خ", "د", "ذ", "ر", "ز", "س", "ش", "ص",
    "ض", "ط", "ظ", "ع", "غ", "ف", "ق", "ك", "ل", "م", "ن", "ه", "و", "ي",
]
NUM_CLASSES = len(CLASS_NAMES)
IMG_SIZE = 32

# Letters that share a skeleton and are distinguished mainly by dots.
# Used in the error analysis; classes not listed are singletons.
DOT_GROUPS = {
    "beh/teh/theh": ["beh", "teh", "theh"],
    "jeem/hah/khah": ["jeem", "hah", "khah"],
    "dal/thal": ["dal", "thal"],
    "reh/zay": ["reh", "zay"],
    "seen/sheen": ["seen", "sheen"],
    "sad/dad": ["sad", "dad"],
    "tah/zah": ["tah", "zah"],
    "ain/ghain": ["ain", "ghain"],
    "feh/qaf": ["feh", "qaf"],
}
CLASS_TO_GROUP = {}
for _group, _letters in DOT_GROUPS.items():
    for _letter in _letters:
        CLASS_TO_GROUP[_letter] = _group
for _letter in CLASS_NAMES:
    CLASS_TO_GROUP.setdefault(_letter, _letter)

# ---------------------------------------------------------------------------
# Dataset download (public mirror of the CSV release)
# ---------------------------------------------------------------------------
DATASET_URL = (
    "https://raw.githubusercontent.com/mloey/"
    "Arabic-Handwritten-Characters-Dataset/master/"
    "Arabic%20Handwritten%20Characters%20Dataset%20CSV.zip"
)
DATASET_PAGE = "https://www.kaggle.com/datasets/ahmedelsawy/arabic-handwritten-characters-dataset"

# ---------------------------------------------------------------------------
# Team / course metadata (used in the report and slides)
# ---------------------------------------------------------------------------
PROJECT_TITLE = (
    "Qalam: Writer-Independent Arabic Handwritten Character Recognition "
    "with Classical and Deep Learning Models"
)
