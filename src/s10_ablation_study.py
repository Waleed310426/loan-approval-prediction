"""Stage 5 (C10): Feature Ablation Study on identical CV and held-out splits."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from src.config import (
    CLEANED_DATA_DIR,
    RAW_KAGGLE_FEATURE_COLUMNS,
    RAW_RESULTS_DIR,
    SPLITS_DIR,
    ensure_directories,
)
from src.s04_model_training import (
    build_pipeline_for_spec,
    extract_positive_scores,
    get_nine_model_specs,
)
from src.s05_hyperparameter_tuning import load_kaggle_train_and_cv_splits

ABLATION_MODELS = [
    "KNN",
    "Logistic Regression",
    "SVM",
    "Random Forest",
    "Shallow Decision Tree",
    "XGBoost",
]

ABLATION_SETS = [
    {
        "feature_set": "all_14_features",
        "excluded_features": "none",
        "include_engineered": True,
        "selected_columns": None,
    },
    {
        "feature_set": "raw_11_only_no_engineered",
        "excluded_features": "total_assets,loan_to_income,asset_coverage",
        "include_engineered": False,
        "selected_columns": None,
    },
    {
        "feature_set": "without_cibil_score",
        "excluded_features": "cibil_score",
        "include_engineered": True,
        "selected_columns": tuple(
            [c for c in RAW_KAGGLE_FEATURE_COLUMNS if c != "cibil_score"]
            + ["total_assets", "loan_to_income", "asset_coverage"]
        ),
    },
    {
        "feature_set": "without_asset_features",
        "excluded_features": "residential/commercial/luxury/bank_asset_value,total_assets,asset_coverage",
        "include_engineered": True,
        "selected_columns": (
            "no_of_dependents",
            "education",
            "self_employed",
            "income_annum",
            "loan_amount",
            "loan_term",
            "cibil_score",
            "loan_to_income",
        ),
    },
    {
        "feature_set": "cibil_and_term_only",
        "excluded_features": "all_except_cibil_score_and_loan_term",
        "include_engineered": False,
        "selected_columns": ("cibil_score", "loan_term"),
    },
    {
        "feature_set": "cibil_score_only",
        "excluded_features": "all_except_cibil_score",
        "include_engineered": False,
        "selected_columns": ("cibil_score",),
    },
]


def run_ablation_study() -> pd.DataFrame:
    """Evaluate 6 feature sets across 6 models on identical 5-fold CV and held-out test splits."""
    ensure_directories()
    model_configs = json.loads(
        (RAW_RESULTS_DIR / "model_configurations.json").read_text(encoding="utf-8")
    )
    X_train, y_train, _, cv_splits = load_kaggle_train_and_cv_splits()

    kaggle_df = pd.read_csv(CLEANED_DATA_DIR / "kaggle_cleaned.csv")
    test_meta = pd.read_csv(SPLITS_DIR / "test_indices.csv")
    test_df = kaggle_df.set_index("loan_id").loc[test_meta["loan_id"]].reset_index()
    X_test = test_df[RAW_KAGGLE_FEATURE_COLUMNS].copy()
    y_test = test_df["y"].astype(int).values

    specs_by_name = {s.name: s for s in get_nine_model_specs()}
    rows = []

    for model_name in ABLATION_MODELS:
        spec = specs_by_name[model_name]
        best_params = model_configs[model_name]["best_pipeline_params"]
        baseline_cv = None
        baseline_test = None

        for ab in ABLATION_SETS:
            cv_f1s, cv_accs = [], []
            for tr_pos, val_pos in cv_splits:
                pipe = build_pipeline_for_spec(
                    spec,
                    include_engineered=ab["include_engineered"],
                    selected_columns_override=ab["selected_columns"],
                )
                pipe.set_params(**best_params)
                pipe.fit(X_train.iloc[tr_pos], y_train.iloc[tr_pos])
                yp = pipe.predict(X_train.iloc[val_pos])
                yv = y_train.iloc[val_pos].values
                cv_f1s.append(float(f1_score(yv, yp, average="macro", zero_division=0)))
                cv_accs.append(float(accuracy_score(yv, yp)))

            full_pipe = build_pipeline_for_spec(
                spec,
                include_engineered=ab["include_engineered"],
                selected_columns_override=ab["selected_columns"],
            )
            full_pipe.set_params(**best_params)
            full_pipe.fit(X_train, y_train)
            y_pred_te = full_pipe.predict(X_test)
            y_score_te, _ = extract_positive_scores(full_pipe, X_test)

            mean_cv_f1 = float(np.mean(cv_f1s))
            test_f1 = float(f1_score(y_test, y_pred_te, average="macro", zero_division=0))
            test_acc = float(accuracy_score(y_test, y_pred_te))
            test_auc = float(roc_auc_score(y_test, y_score_te))

            if ab["feature_set"] == "all_14_features":
                baseline_cv = mean_cv_f1
                baseline_test = test_f1

            rows.append(
                {
                    "model": model_name,
                    "feature_set": ab["feature_set"],
                    "excluded_features": ab["excluded_features"],
                    "cv_f1_macro_mean": round(mean_cv_f1, 6),
                    "cv_f1_macro_std": round(float(np.std(cv_f1s, ddof=1)), 6),
                    "cv_accuracy_mean": round(float(np.mean(cv_accs)), 6),
                    "test_f1_macro": round(test_f1, 6),
                    "test_accuracy": round(test_acc, 6),
                    "test_roc_auc": round(test_auc, 6),
                    "delta_cv_f1_vs_full": round(mean_cv_f1 - baseline_cv, 6),
                    "delta_test_f1_vs_full": round(test_f1 - baseline_test, 6),
                }
            )
        print(f"  [Ablation] {model_name:<24} baseline_F1={baseline_test:.4f}")

    out_df = pd.DataFrame(rows)
    out_df.to_csv(RAW_RESULTS_DIR / "ablation_results.csv", index=False)
    return out_df


if __name__ == "__main__":
    run_ablation_study()
