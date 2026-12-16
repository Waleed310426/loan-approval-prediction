"""Stage 5 (C11): Fold-safe SMOTE-NC vs No-SMOTE comparison on identical splits."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.config import (
    CLEANED_DATA_DIR,
    RAW_KAGGLE_FEATURE_COLUMNS,
    RAW_RESULTS_DIR,
    SPLITS_DIR,
    ensure_directories,
    load_seeds,
)
from src.s04_model_training import (
    build_pipeline_for_spec,
    extract_positive_scores,
    get_nine_model_specs,
)
from src.s05_hyperparameter_tuning import load_kaggle_train_and_cv_splits

SMOTE_MODELS = [
    "KNN",
    "Logistic Regression",
    "SVM",
    "Random Forest",
    "Shallow Decision Tree",
    "XGBoost",
]


def run_smote_analysis() -> pd.DataFrame:
    """Compare No-SMOTE vs inside-fold SMOTE-NC on identical CV and held-out splits."""
    ensure_directories()
    seeds = load_seeds()
    smote_seed = seeds["smote_nc_seed"]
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

    for model_name in SMOTE_MODELS:
        spec = specs_by_name[model_name]
        best_params = model_configs[model_name]["best_pipeline_params"]
        no_smote_test_f1 = None
        no_smote_cv_f1 = None

        for use_smote in [False, True]:
            label = "with_smote_nc_inside_folds" if use_smote else "without_smote"
            cv_f1s = []
            for tr_pos, val_pos in cv_splits:
                pipe = build_pipeline_for_spec(
                    spec, use_smote_nc=use_smote, smote_seed=smote_seed
                )
                pipe.set_params(**best_params)
                pipe.fit(X_train.iloc[tr_pos], y_train.iloc[tr_pos])
                yp = pipe.predict(X_train.iloc[val_pos])
                cv_f1s.append(
                    float(f1_score(y_train.iloc[val_pos], yp, average="macro", zero_division=0))
                )

            full_pipe = build_pipeline_for_spec(
                spec, use_smote_nc=use_smote, smote_seed=smote_seed
            )
            full_pipe.set_params(**best_params)
            full_pipe.fit(X_train, y_train)
            y_pred = full_pipe.predict(X_test)
            y_score, _ = extract_positive_scores(full_pipe, X_test)

            cv_mean = float(np.mean(cv_f1s))
            t_acc = float(accuracy_score(y_test, y_pred))
            t_prec = float(precision_score(y_test, y_pred, average="macro", zero_division=0))
            t_rec = float(recall_score(y_test, y_pred, average="macro", zero_division=0))
            t_f1 = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
            t_auc = float(roc_auc_score(y_test, y_score))

            if not use_smote:
                no_smote_cv_f1 = cv_mean
                no_smote_test_f1 = t_f1

            rows.append(
                {
                    "model": model_name,
                    "resampling": label,
                    "smote_seed": smote_seed if use_smote else None,
                    "cv_f1_macro_mean": round(cv_mean, 6),
                    "cv_f1_macro_std": round(float(np.std(cv_f1s, ddof=1)), 6),
                    "test_accuracy": round(t_acc, 6),
                    "test_precision_macro": round(t_prec, 6),
                    "test_recall_macro": round(t_rec, 6),
                    "test_f1_macro": round(t_f1, 6),
                    "test_roc_auc": round(t_auc, 6),
                    "delta_cv_f1_vs_no_smote": round(cv_mean - no_smote_cv_f1, 6),
                    "delta_test_f1_vs_no_smote": round(t_f1 - no_smote_test_f1, 6),
                }
            )
        print(
            f"  [SMOTE-NC] {model_name:<24} no_smote_F1={no_smote_test_f1:.4f} | "
            f"smote_F1={rows[-1]['test_f1_macro']:.4f}"
        )

    out_df = pd.DataFrame(rows)
    out_df.to_csv(RAW_RESULTS_DIR / "smote_results.csv", index=False)
    return out_df


if __name__ == "__main__":
    run_smote_analysis()
