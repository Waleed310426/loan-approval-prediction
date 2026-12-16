"""Automated validation tests verifying zero data leakage, metric consistency, and outputs."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from src.config import (
    CLEANED_DATA_DIR,
    EXCEL_DIR,
    FIGURES_DIR,
    NINE_MODEL_NAMES,
    RAW_DATA_DIR,
    RAW_RESULTS_DIR,
    SPLITS_DIR,
    TABLES_DIR,
)


def _slug(name: str) -> str:
    return name.lower().replace(" ", "_").replace("+", "plus").replace("-", "_")


def test_zero_leakage_splits_and_ids() -> None:
    """Ensure train (3415) and test (854) IDs have zero overlap and all CV folds stay inside train."""
    train_df = pd.read_csv(SPLITS_DIR / "train_indices.csv")
    test_df = pd.read_csv(SPLITS_DIR / "test_indices.csv")
    cv_df = pd.read_csv(SPLITS_DIR / "cv_fold_assignments.csv")
    nested_outer = pd.read_csv(SPLITS_DIR / "nested_outer_folds.csv")
    nested_inner = pd.read_csv(SPLITS_DIR / "nested_inner_folds.csv")

    assert len(train_df) == 3415
    assert len(test_df) == 854
    assert train_df["loan_id"].is_unique
    assert test_df["loan_id"].is_unique

    train_ids = set(train_df["loan_id"])
    test_ids = set(test_df["loan_id"])
    assert train_ids.isdisjoint(test_ids), "Train and test loan_ids overlap!"

    assert set(cv_df["loan_id"]).issubset(train_ids)
    assert set(cv_df["loan_id"]).isdisjoint(test_ids)
    assert set(nested_outer["loan_id"]).issubset(train_ids)
    assert set(nested_inner["loan_id"]).issubset(train_ids)


def test_uci_cleaned_and_splits() -> None:
    """Verify official UCI dataset integrity (690 rows, 307+/383-) and disjoint splits."""
    uci_df = pd.read_csv(CLEANED_DATA_DIR / "uci_cleaned.csv")
    assert len(uci_df) == 690
    assert int((uci_df["y"] == 1).sum()) == 307
    assert int((uci_df["y"] == 0).sum()) == 383

    holdout = pd.read_csv(SPLITS_DIR / "uci_holdout_split.csv")
    tr_ids = set(holdout.loc[holdout["split"] == "train", "uci_id"])
    te_ids = set(holdout.loc[holdout["split"] == "test", "uci_id"])
    assert tr_ids.isdisjoint(te_ids)
    assert len(tr_ids) + len(te_ids) == 690


def test_benchmark_metrics_match_raw_predictions() -> None:
    """Recompute Accuracy, Macro F1, and Confusion Matrices from test_predictions.csv."""
    bench = pd.read_csv(RAW_RESULTS_DIR / "benchmark_results.csv")
    preds = pd.read_csv(RAW_RESULTS_DIR / "test_predictions.csv")
    probs = pd.read_csv(RAW_RESULTS_DIR / "prediction_probabilities.csv")
    cm_df = pd.read_csv(RAW_RESULTS_DIR / "confusion_matrices.csv")

    assert list(bench["model"]) == NINE_MODEL_NAMES
    assert len(preds) == 854
    assert len(probs) == 854

    y_true = preds["y_true"].astype(int).values
    for model_name in NINE_MODEL_NAMES:
        y_pred = preds[f"pred_{_slug(model_name)}"].astype(int).values
        row = bench.loc[bench["model"] == model_name].iloc[0]
        cm_row = cm_df.loc[cm_df["model"] == model_name].iloc[0]

        assert np.isclose(row["accuracy"], accuracy_score(y_true, y_pred), atol=1e-4)
        assert np.isclose(
            row["f1_macro"], f1_score(y_true, y_pred, average="macro", zero_division=0), atol=1e-4
        )
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        assert (int(cm_row["tn"]), int(cm_row["fp"]), int(cm_row["fn"]), int(cm_row["tp"])) == (
            int(tn),
            int(fp),
            int(fn),
            int(tp),
        )


def test_uci_and_robustness_outputs_present() -> None:
    """Confirm UCI replication and Stage 5 robustness CSVs exist and match expected structure."""
    uci_bench = pd.read_csv(RAW_RESULTS_DIR / "uci_benchmark_results.csv")
    assert len(uci_bench) == 9
    assert int(uci_bench["applicable_to_uci"].sum()) == 7

    stat_df = pd.read_csv(RAW_RESULTS_DIR / "statistical_tests.csv")
    assert len(stat_df) == 36
    assert "p_holm" in stat_df.columns

    ci_df = pd.read_csv(RAW_RESULTS_DIR / "confidence_intervals.csv")
    assert len(ci_df) == 27

    assert (RAW_RESULTS_DIR / "permutation_importance.csv").exists()
    assert (RAW_RESULTS_DIR / "ablation_results.csv").exists()
    assert (RAW_RESULTS_DIR / "smote_results.csv").exists()
    assert (RAW_RESULTS_DIR / "group_level_results.csv").exists()
    assert (RAW_RESULTS_DIR / "computational_cost.csv").exists()
    assert (RAW_RESULTS_DIR / "negative_assets_sensitivity.csv").exists()
    assert (RAW_RESULTS_DIR / "decision_tree_rules.txt").exists()


def test_publication_figures_tables_and_excel_exist() -> None:
    """Confirm all 13 figures (PNG/PDF/SVG/CSV), 11 tables (CSV/TeX), and 6 Excel files exist."""
    fig_manifest = pd.read_csv(FIGURES_DIR / "figure_data_manifest.csv")
    assert len(fig_manifest) == 13
    for _, r in fig_manifest.iterrows():
        for col in ["png_300dpi", "pdf_vector", "svg_vector", "plot_data_csv"]:
            p = FIGURES_DIR / r[col]
            assert p.exists() and p.stat().st_size > 0, f"Missing figure artifact: {p}"

    tbl_manifest = pd.read_csv(TABLES_DIR / "tables_manifest.csv")
    assert len(tbl_manifest) == 11
    for _, r in tbl_manifest.iterrows():
        for col in ["csv", "latex"]:
            p = TABLES_DIR / r[col]
            assert p.exists() and p.stat().st_size > 0, f"Missing table artifact: {p}"

    expected_excel = [
        "01_Data_Verification.xlsx",
        "02_Kaggle_Results.xlsx",
        "03_CV_and_Configuration.xlsx",
        "04_Robustness_and_Explainability.xlsx",
        "05_UCI_Results.xlsx",
        "06_Paper_Tables.xlsx",
    ]
    for name in expected_excel:
        p = EXCEL_DIR / name
        assert p.exists() and p.stat().st_size > 0, f"Missing Excel workbook: {p}"
    assert (RAW_DATA_DIR / "data_dictionary.csv").exists()
    assert (RAW_DATA_DIR / "dataset_checksums.csv").exists()
