"""Stage 6 (C16): Generate all 11 scientific paper tables in CSV and LaTeX formats."""
from __future__ import annotations

import json

import pandas as pd

from src.config import (
    NINE_MODEL_NAMES,
    RAW_DATA_DIR,
    RAW_RESULTS_DIR,
    TABLES_DIR,
    ensure_directories,
)


def _escape_latex(val: object) -> str:
    s = "" if pd.isna(val) else str(val)
    for ch, rep in [
        ("\\", r"\textbackslash{}"),
        ("&", r"\&"),
        ("%", r"\%"),
        ("$", r"\$"),
        ("#", r"\#"),
        ("_", r"\_"),
        ("{", r"\{"),
        ("}", r"\}"),
    ]:
        s = s.replace(ch, rep)
    return s


def _df_to_latex(df: pd.DataFrame, caption: str, label: str) -> str:
    cols = list(df.columns)
    col_fmt = "l" * len(cols)
    header = " & ".join(_escape_latex(c) for c in cols) + r" \\"
    body_lines = [
        " & ".join(_escape_latex(v) for v in row) + r" \\"
        for row in df.itertuples(index=False, name=None)
    ]
    return "\n".join(
        [
            r"\begin{table}[htbp]",
            r"\centering",
            rf"\caption{{{_escape_latex(caption)}}}",
            rf"\label{{{label}}}",
            rf"\begin{{tabular}}{{{col_fmt}}}",
            r"\toprule",
            header,
            r"\midrule",
            *body_lines,
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table}",
            "",
        ]
    )


def _save_table(df: pd.DataFrame, stem: str, caption: str, label: str) -> dict:
    csv_path = TABLES_DIR / f"{stem}.csv"
    tex_path = TABLES_DIR / f"{stem}.tex"
    df.to_csv(csv_path, index=False)
    tex_path.write_text(_df_to_latex(df, caption, label), encoding="utf-8")
    return {"table_id": stem[:8], "stem": stem, "rows": len(df), "csv": csv_path.name, "latex": tex_path.name}


def generate_all_tables() -> pd.DataFrame:
    """Create Tables 1 through 11 directly from verified Stage 2-5 CSVs."""
    ensure_directories()
    manifest = []

    # Table 1: Dataset Summary (Kaggle & UCI)
    clean_rep = json.loads((RAW_RESULTS_DIR / "data_cleaning_report.json").read_text(encoding="utf-8"))
    k_rep = clean_rep["kaggle_loan_approval"]
    u_rep = clean_rep["uci_credit_approval"]
    t1 = pd.DataFrame(
        [
            {
                "Dataset": "Kaggle Loan Approval",
                "Rows": k_rep["rows_before"],
                "Raw_Cols": k_rep["cols_before"],
                "Positive_Class": f"Approved ({k_rep['target_distribution']['Approved']})",
                "Negative_Class": f"Rejected ({k_rep['target_distribution']['Rejected']})",
                "Missing_Entries": k_rep["missing_total"],
                "Notes": f"{k_rep['negative_residential_assets_count']} negative residential_assets rows",
            },
            {
                "Dataset": "UCI Credit Approval",
                "Rows": u_rep["rows_before"],
                "Raw_Cols": u_rep["cols_before"],
                "Positive_Class": f"+ ({u_rep['target_distribution']['+']})",
                "Negative_Class": f"- ({u_rep['target_distribution']['-']})",
                "Missing_Entries": u_rep["missing_total"],
                "Notes": f"{u_rep['cases_with_missing']} cases with '?'; CC BY 4.0",
            },
        ]
    )
    manifest.append(_save_table(t1, "Table_01_dataset_summary", "Summary of Primary (Kaggle) and Replication (UCI) Datasets", "tab:dataset_summary"))

    # Table 2: Training Split EDA Numeric Summary
    t2 = pd.read_csv(RAW_RESULTS_DIR / "eda_numeric_summary_train.csv")
    manifest.append(_save_table(t2, "Table_02_eda_numeric_summary", "Descriptive Statistics of Numeric and Engineered Features (Train Split, N=3,415)", "tab:eda_summary"))

    # Table 3: Model Configurations & Best Hyperparameters
    t3 = pd.read_csv(RAW_RESULTS_DIR / "best_hyperparameters.csv")
    manifest.append(_save_table(t3, "Table_03_model_configurations", "Hyperparameter Configurations Selected Strictly via 5-Fold CV on Training Set", "tab:model_configs"))

    # Table 4: Main Held-Out Test Benchmark (N=854) with 95% CI
    bench = pd.read_csv(RAW_RESULTS_DIR / "benchmark_results.csv")
    cm = pd.read_csv(RAW_RESULTS_DIR / "confusion_matrices.csv")
    ci = pd.read_csv(RAW_RESULTS_DIR / "confidence_intervals.csv")
    ci_f1 = ci[ci["metric"] == "f1_macro"][["model", "ci_lower_95", "ci_upper_95"]].rename(
        columns={"ci_lower_95": "f1_ci_low", "ci_upper_95": "f1_ci_high"}
    )
    t4 = bench.merge(cm[["model", "tn", "fp", "fn", "tp"]], on="model").merge(ci_f1, on="model")
    t4 = t4[
        [
            "model",
            "accuracy",
            "precision_macro",
            "recall_macro",
            "f1_macro",
            "f1_ci_low",
            "f1_ci_high",
            "roc_auc",
            "tn",
            "fp",
            "fn",
            "tp",
        ]
    ]
    manifest.append(_save_table(t4, "Table_04_kaggle_benchmark_results", "Held-Out Test Set Performance Across All 9 Models (N=854)", "tab:kaggle_benchmark"))

    # Table 5: 5-Fold CV & Repeated 5x3 Nested CV Comparison
    cv_df = pd.read_csv(RAW_RESULTS_DIR / "cross_validation_results.csv")
    cv_sum = (
        cv_df.groupby("model", sort=False)
        .agg(cv5_f1_mean=("f1_macro", "mean"), cv5_f1_std=("f1_macro", "std"), cv5_auc_mean=("roc_auc", "mean"))
        .reset_index()
    )
    ncv_sum = pd.read_csv(RAW_RESULTS_DIR / "nested_cv_summary.csv")[
        ["model", "f1_macro_mean", "f1_macro_std", "roc_auc_mean", "roc_auc_std"]
    ].rename(
        columns={
            "f1_macro_mean": "nested_f1_mean",
            "f1_macro_std": "nested_f1_std",
            "roc_auc_mean": "nested_auc_mean",
            "roc_auc_std": "nested_auc_std",
        }
    )
    t5 = cv_sum.merge(ncv_sum, on="model")
    for col in [c for c in t5.columns if c != "model"]:
        t5[col] = t5[col].round(4)
    manifest.append(_save_table(t5, "Table_05_nested_cv_results", "Internal Validation: 5-Fold CV vs Repeated 5x3 Nested CV (N=3,415)", "tab:nested_cv"))

    # Table 6: Paired Statistical Comparisons (McNemar + Holm)
    stat_df = pd.read_csv(RAW_RESULTS_DIR / "statistical_tests.csv")
    t6 = stat_df[
        (stat_df["model_a"] == "Shallow Decision Tree") | (stat_df["model_b"] == "Shallow Decision Tree")
    ][["model_a", "model_b", "n10_a_only_correct", "n01_b_only_correct", "p_raw", "p_holm", "significant_holm_0_05", "acc_diff_a_minus_b"]].copy()
    manifest.append(_save_table(t6, "Table_06_statistical_comparisons", "Pairwise McNemar Tests Against Shallow Decision Tree (Holm-Corrected)", "tab:mcnemar"))

    # Table 7: Multi-model Permutation Importance
    perm_df = pd.read_csv(RAW_RESULTS_DIR / "permutation_importance.csv")
    t7 = perm_df.pivot(index="feature", columns="model", values="importance_mean").reset_index()
    manifest.append(_save_table(t7, "Table_07_permutation_importance", "Mean Permutation Importance (Macro F1 Drop, 30 Repeats on Held-Out Test)", "tab:perm_importance"))

    # Table 8: Feature Ablation Study
    ab_df = pd.read_csv(RAW_RESULTS_DIR / "ablation_results.csv")
    t8 = ab_df[["model", "feature_set", "cv_f1_macro_mean", "test_f1_macro", "test_roc_auc", "delta_test_f1_vs_full"]]
    manifest.append(_save_table(t8, "Table_08_feature_ablation", "Feature Ablation Results Across Models on Identical Splits", "tab:ablation"))

    # Table 9: SMOTE-NC & Negative-Assets Sensitivity
    sm_df = pd.read_csv(RAW_RESULTS_DIR / "smote_results.csv")[
        ["model", "resampling", "cv_f1_macro_mean", "test_f1_macro", "delta_test_f1_vs_no_smote"]
    ].rename(columns={"resampling": "condition", "delta_test_f1_vs_no_smote": "delta_test_f1"})
    sm_df["experiment"] = "SMOTE-NC"
    neg_df = pd.read_csv(RAW_RESULTS_DIR / "negative_assets_sensitivity.csv")[
        ["model", "handling_rule", "cv_f1_macro_mean", "test_f1_macro", "delta_test_f1_vs_raw"]
    ].rename(columns={"handling_rule": "condition", "delta_test_f1_vs_raw": "delta_test_f1"})
    neg_df["experiment"] = "Negative_Assets"
    t9 = pd.concat([sm_df, neg_df], ignore_index=True)[
        ["experiment", "model", "condition", "cv_f1_macro_mean", "test_f1_macro", "delta_test_f1"]
    ]
    manifest.append(_save_table(t9, "Table_09_robustness_sensitivity", "SMOTE-NC and Negative-Assets Handling Sensitivity Analyses", "tab:robustness"))

    # Table 10: Group-Level Evaluation & Computational Cost
    grp_df = pd.read_csv(RAW_RESULTS_DIR / "group_level_results.csv")
    cost_df = pd.read_csv(RAW_RESULTS_DIR / "computational_cost.csv")[
        ["model", "fit_time_sec_mean", "predict_per_sample_ms", "serialized_pipeline_kb"]
    ]
    t10 = grp_df[
        ["model", "group_column", "group_value", "denominator_n", "f1_macro", "f1_macro_ci_lower_95", "f1_macro_ci_upper_95"]
    ].merge(cost_df, on="model")
    manifest.append(_save_table(t10, "Table_10_group_level_and_cost", "Subgroup Evaluation and Computational Cost Across All 9 Models", "tab:group_cost"))

    # Table 11: Independent UCI Credit Approval Replication
    uci_df = pd.read_csv(RAW_RESULTS_DIR / "uci_benchmark_results.csv")[
        ["model", "applicable_to_uci", "cv_f1_macro_mean", "cv_f1_macro_std", "holdout_accuracy", "holdout_f1_macro", "holdout_roc_auc"]
    ]
    manifest.append(_save_table(uci_df, "Table_11_uci_replication", "Independent Replication on Official UCI Credit Approval Dataset (N=690)", "tab:uci_replication"))

    man_df = pd.DataFrame(manifest)
    man_df.to_csv(TABLES_DIR / "tables_manifest.csv", index=False)
    print(f"Stage 6 Tables complete: {len(man_df)} tables generated in CSV + LaTeX.")
    return man_df


if __name__ == "__main__":
    generate_all_tables()
