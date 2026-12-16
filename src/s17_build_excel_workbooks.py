"""Stage 6 (P07): Build the 6 structured Excel workbooks strictly from verified CSV outputs."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.config import (
    EXCEL_DIR,
    FIGURES_DIR,
    RAW_DATA_DIR,
    RAW_RESULTS_DIR,
    SPLITS_DIR,
    TABLES_DIR,
    ensure_directories,
    load_seeds,
)


def _write_workbook(filename: str, sheets: dict[str, pd.DataFrame]) -> None:
    out_path = EXCEL_DIR / filename
    with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
        for sheet_name, df in sheets.items():
            safe_name = sheet_name[:31]
            df.to_excel(writer, sheet_name=safe_name, index=False)


def build_all_excel_workbooks() -> list[str]:
    """Generate 01_Data_Verification.xlsx through 06_Paper_Tables.xlsx from CSVs only."""
    ensure_directories()
    created = []

    # 1. 01_Data_Verification.xlsx
    clean_json = json.loads((RAW_RESULTS_DIR / "data_cleaning_report.json").read_text(encoding="utf-8"))
    uci_match_df = pd.DataFrame(
        [
            {
                "check": "Official UCI Shape & Target",
                "rows": clean_json["uci_credit_approval"]["rows_after"],
                "cols_raw": clean_json["uci_credit_approval"]["cols_before"],
                "missing_total": clean_json["uci_credit_approval"]["missing_total"],
                "cases_with_missing": clean_json["uci_credit_approval"]["cases_with_missing"],
                "target_counts": json.dumps(clean_json["uci_credit_approval"]["target_distribution"]),
            }
        ]
    )
    _write_workbook(
        "01_Data_Verification.xlsx",
        {
            "Metadata": pd.read_csv(RAW_DATA_DIR / "metadata_summary.csv"),
            "Data_dictionary": pd.read_csv(RAW_DATA_DIR / "data_dictionary.csv"),
            "Distribution": pd.read_csv(RAW_RESULTS_DIR / "data_distribution_report.csv"),
            "Cleaning": pd.read_csv(RAW_RESULTS_DIR / "data_cleaning_report.csv"),
            "Verification": pd.read_csv(RAW_RESULTS_DIR / "dataset_verification_report.csv"),
            "Checksums": pd.read_csv(RAW_DATA_DIR / "dataset_checksums.csv"),
            "UCI_match": uci_match_df,
        },
    )
    created.append("01_Data_Verification.xlsx")

    # 2. 02_Kaggle_Results.xlsx
    _write_workbook(
        "02_Kaggle_Results.xlsx",
        {
            "Benchmark": pd.read_csv(RAW_RESULTS_DIR / "benchmark_results.csv"),
            "Test_predictions": pd.read_csv(RAW_RESULTS_DIR / "test_predictions.csv"),
            "Prediction_scores": pd.read_csv(RAW_RESULTS_DIR / "prediction_probabilities.csv"),
            "Confusion": pd.read_csv(RAW_RESULTS_DIR / "confusion_matrices.csv"),
            "Classification": pd.read_csv(RAW_RESULTS_DIR / "classification_reports.csv"),
        },
    )
    created.append("02_Kaggle_Results.xlsx")

    # 3. 03_CV_and_Configuration.xlsx
    seeds = load_seeds()
    seeds_df = pd.DataFrame(
        [{"key": k, "value": json.dumps(v) if isinstance(v, dict) else v} for k, v in seeds.items()]
    )
    cfg_json = json.loads((RAW_RESULTS_DIR / "model_configurations.json").read_text(encoding="utf-8"))
    cfg_rows = [
        {
            "model": m,
            "selected_columns": json.dumps(v["selected_columns"]),
            "scale_numeric": v["scale_numeric"],
            "best_pipeline_params": json.dumps(v["best_pipeline_params"]),
            "selection_metric": v["selection_metric"],
            "decision_threshold": v["decision_threshold"],
            "model_seed": v["model_seed"],
        }
        for m, v in cfg_json.items()
    ]
    splits_summary = pd.DataFrame(
        [
            {"split_file": f.name, "rows": sum(1 for _ in f.open("r", encoding="utf-8")) - 1}
            for f in sorted(SPLITS_DIR.glob("*.csv"))
        ]
    )
    _write_workbook(
        "03_CV_and_Configuration.xlsx",
        {
            "CV": pd.read_csv(RAW_RESULTS_DIR / "cross_validation_results.csv"),
            "Nested_CV": pd.read_csv(RAW_RESULTS_DIR / "nested_cv_results.csv"),
            "Nested_CV_Summary": pd.read_csv(RAW_RESULTS_DIR / "nested_cv_summary.csv"),
            "Search": pd.read_csv(RAW_RESULTS_DIR / "hyperparameter_search_results.csv"),
            "Splits": splits_summary,
            "Model_configs": pd.DataFrame(cfg_rows),
            "Seeds": seeds_df,
        },
    )
    created.append("03_CV_and_Configuration.xlsx")

    # 4. 04_Robustness_and_Explainability.xlsx
    _write_workbook(
        "04_Robustness_and_Explainability.xlsx",
        {
            "Ablation": pd.read_csv(RAW_RESULTS_DIR / "ablation_results.csv"),
            "Permutation": pd.read_csv(RAW_RESULTS_DIR / "permutation_importance.csv"),
            "SMOTE_NC": pd.read_csv(RAW_RESULTS_DIR / "smote_results.csv"),
            "Groups": pd.read_csv(RAW_RESULTS_DIR / "group_level_results.csv"),
            "Statistics": pd.read_csv(RAW_RESULTS_DIR / "statistical_tests.csv"),
            "CI": pd.read_csv(RAW_RESULTS_DIR / "confidence_intervals.csv"),
            "Negative_assets": pd.read_csv(RAW_RESULTS_DIR / "negative_assets_sensitivity.csv"),
            "Cost": pd.read_csv(RAW_RESULTS_DIR / "computational_cost.csv"),
        },
    )
    created.append("04_Robustness_and_Explainability.xlsx")

    # 5. 05_UCI_Results.xlsx
    uci_cfg = json.loads((RAW_RESULTS_DIR / "uci_model_configurations.json").read_text(encoding="utf-8"))
    uci_cfg_df = pd.DataFrame(
        [
            {
                "model": m,
                "cv_best_params": json.dumps(v["cv_best_params"]),
                "holdout_train_best_params": json.dumps(v["holdout_train_best_params"]),
                "uci_seed": v["uci_seed"],
            }
            for m, v in uci_cfg.items()
        ]
    )
    ver_df = pd.read_csv(RAW_RESULTS_DIR / "dataset_verification_report.csv")
    uci_checks = ver_df[ver_df["dataset"] == "uci_credit_approval"]
    _write_workbook(
        "05_UCI_Results.xlsx",
        {
            "Benchmark": pd.read_csv(RAW_RESULTS_DIR / "uci_benchmark_results.csv"),
            "Predictions": pd.read_csv(RAW_RESULTS_DIR / "uci_test_predictions.csv"),
            "Scores": pd.read_csv(RAW_RESULTS_DIR / "uci_prediction_probabilities.csv"),
            "Folds": pd.read_csv(RAW_RESULTS_DIR / "uci_cv_fold_results.csv"),
            "Config": uci_cfg_df,
            "Data_checks": uci_checks,
        },
    )
    created.append("05_UCI_Results.xlsx")

    # 6. 06_Paper_Tables.xlsx
    table_sheets = {}
    for idx in range(1, 12):
        matches = sorted(TABLES_DIR.glob(f"Table_{idx:02d}_*.csv"))
        if matches:
            table_sheets[f"Tables_{idx:02d}"] = pd.read_csv(matches[0])
    table_sheets["Figure_data_manifest"] = pd.read_csv(FIGURES_DIR / "figure_data_manifest.csv")
    _write_workbook("06_Paper_Tables.xlsx", table_sheets)
    created.append("06_Paper_Tables.xlsx")

    print("Stage 6 Excel workbooks created:", created)
    return created


if __name__ == "__main__":
    build_all_excel_workbooks()
