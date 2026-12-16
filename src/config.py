"""Portable paths, protocol constants, and model definitions for the paper pipeline."""
from __future__ import annotations

import json
from pathlib import Path

# Portable project root (works from any machine or working directory)
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
CLEANED_DATA_DIR: Path = DATA_DIR / "cleaned"
LEGACY_KAGGLE_CSV: Path = DATA_DIR / "loan_approval_dataset.csv"
RAW_KAGGLE_CSV: Path = RAW_DATA_DIR / "loan_approval_dataset.csv"
RAW_UCI_DATA: Path = RAW_DATA_DIR / "crx.data"
RAW_UCI_NAMES: Path = RAW_DATA_DIR / "crx.names"

SPLITS_DIR: Path = PROJECT_ROOT / "splits"
SEEDS_FILE: Path = SPLITS_DIR / "random_seeds.json"

RESULTS_DIR: Path = PROJECT_ROOT / "results"
RAW_RESULTS_DIR: Path = RESULTS_DIR / "raw"
FIGURES_DIR: Path = RESULTS_DIR / "figures"
TABLES_DIR: Path = RESULTS_DIR / "tables"
EXCEL_DIR: Path = RESULTS_DIR / "excel"

TESTS_DIR: Path = PROJECT_ROOT / "tests"

# Official dataset sources
KAGGLE_SOURCE_URL = (
    "https://www.kaggle.com/datasets/architsharma01/loan-approval-prediction-dataset"
)
UCI_PAGE_URL = "https://archive.ics.uci.edu/dataset/27/credit+approval"
UCI_DATA_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/credit-screening/crx.data"
)
UCI_NAMES_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/credit-screening/crx.names"
)
UCI_DOI = "10.24432/C5Q306"
UCI_LICENSE = "CC BY 4.0"

# Protocol definitions
PRIMARY_METRIC = "f1_macro"
POSITIVE_CLASS_LABEL = "Approved"
POSITIVE_CLASS_INT = 1
NEGATIVE_CLASS_LABEL = "Rejected"
NEGATIVE_CLASS_INT = 0

RAW_KAGGLE_FEATURE_COLUMNS = [
    "no_of_dependents",
    "education",
    "self_employed",
    "income_annum",
    "loan_amount",
    "loan_term",
    "cibil_score",
    "residential_assets_value",
    "commercial_assets_value",
    "luxury_assets_value",
    "bank_asset_value",
]

ENGINEERED_FEATURES = [
    "total_assets",
    "loan_to_income",
    "asset_coverage",
]

KAGGLE_CATEGORICAL_COLS = ["education", "self_employed"]

# Exact 9 models required by the scientific protocol
NINE_MODEL_NAMES = [
    "Majority Baseline",
    "KNN",
    "Logistic Regression",
    "SVM",
    "Random Forest",
    "Score-only Decision Stump",
    "Score + Term Tree",
    "Shallow Decision Tree",
    "XGBoost",
]


def load_seeds() -> dict:
    """Load deterministic seeds and protocol settings from splits/random_seeds.json."""
    with SEEDS_FILE.open("r", encoding="utf-8") as f:
        return json.load(f)


def ensure_directories() -> None:
    """Create all required output directories if they do not exist."""
    for d in (
        RAW_DATA_DIR,
        CLEANED_DATA_DIR,
        SPLITS_DIR,
        RAW_RESULTS_DIR,
        FIGURES_DIR,
        TABLES_DIR,
        EXCEL_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)
