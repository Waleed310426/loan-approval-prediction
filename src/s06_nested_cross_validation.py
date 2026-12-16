"""Stage 4 (C06): Repeated Stratified Nested Cross-Validation (internal training evaluation)."""
from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV

from src.config import (
    CLEANED_DATA_DIR,
    PRIMARY_METRIC,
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


def run_nested_cross_validation() -> pd.DataFrame:
    """Execute 3x5 outer / 3-fold inner Nested CV strictly inside training data."""
    ensure_directories()
    kaggle_df = pd.read_csv(CLEANED_DATA_DIR / "kaggle_cleaned.csv")
    train_meta = pd.read_csv(SPLITS_DIR / "train_indices.csv")
    outer_df = pd.read_csv(SPLITS_DIR / "nested_outer_folds.csv")
    inner_df = pd.read_csv(SPLITS_DIR / "nested_inner_folds.csv")

    train_df = kaggle_df.set_index("loan_id").loc[train_meta["loan_id"]].reset_index()
    id_to_pos = {int(lid): pos for pos, lid in enumerate(train_df["loan_id"].values)}

    X_train = train_df[RAW_KAGGLE_FEATURE_COLUMNS].copy()
    y_train = train_df["y"].astype(int).copy()

    # Precompute outer/inner fold index mappings from persisted CSVs
    outer_tasks: list[dict[str, Any]] = []
    for (rep, ofold), o_sub in outer_df.groupby(["repeat", "outer_fold"], sort=True):
        out_tr_ids = o_sub.loc[o_sub["role"] == "outer_train", "loan_id"].values
        out_val_ids = o_sub.loc[o_sub["role"] == "outer_val", "loan_id"].values
        out_tr_pos = np.array([id_to_pos[int(i)] for i in out_tr_ids], dtype=int)
        out_val_pos = np.array([id_to_pos[int(i)] for i in out_val_ids], dtype=int)
        assert set(out_tr_pos).isdisjoint(set(out_val_pos))

        out_tr_id_to_rel = {int(lid): idx for idx, lid in enumerate(out_tr_ids)}
        in_sub = inner_df[
            (inner_df["repeat"] == rep) & (inner_df["outer_fold"] == ofold)
        ]
        inner_cv = []
        for ifold, f_sub in in_sub.groupby("inner_fold", sort=True):
            in_tr_ids = f_sub.loc[f_sub["role"] == "inner_train", "loan_id"].values
            in_val_ids = f_sub.loc[f_sub["role"] == "inner_val", "loan_id"].values
            in_tr_rel = np.array([out_tr_id_to_rel[int(i)] for i in in_tr_ids], dtype=int)
            in_val_rel = np.array([out_tr_id_to_rel[int(i)] for i in in_val_ids], dtype=int)
            assert set(in_tr_rel).isdisjoint(set(in_val_rel))
            inner_cv.append((in_tr_rel, in_val_rel))

        outer_tasks.append(
            {
                "repeat": int(rep),
                "outer_fold": int(ofold),
                "out_tr_pos": out_tr_pos,
                "out_val_pos": out_val_pos,
                "out_val_ids": out_val_ids,
                "inner_cv": inner_cv,
            }
        )

    specs = get_nine_model_specs()
    nested_rows = []
    oof_rows = []

    for spec in specs:
        for task in outer_tasks:
            out_tr_pos = task["out_tr_pos"]
            out_val_pos = task["out_val_pos"]
            X_out_tr = X_train.iloc[out_tr_pos]
            y_out_tr = y_train.iloc[out_tr_pos]
            X_out_val = X_train.iloc[out_val_pos]
            y_out_val = y_train.iloc[out_val_pos]

            pipe = build_pipeline_for_spec(spec)
            gs = GridSearchCV(
                estimator=pipe,
                param_grid=spec.param_grid,
                cv=task["inner_cv"],
                scoring=PRIMARY_METRIC,
                refit=True,
                n_jobs=-1,
            )
            gs.fit(X_out_tr, y_out_tr)

            y_pred = gs.best_estimator_.predict(X_out_val)
            y_score, _ = extract_positive_scores(gs.best_estimator_, X_out_val)
            try:
                auc_val = float(roc_auc_score(y_out_val, y_score))
            except ValueError:
                auc_val = 0.5

            nested_rows.append(
                {
                    "model": spec.name,
                    "repeat": task["repeat"],
                    "outer_fold": task["outer_fold"],
                    "n_outer_train": int(len(out_tr_pos)),
                    "n_outer_val": int(len(out_val_pos)),
                    "inner_best_f1_macro": round(float(gs.best_score_), 6),
                    "outer_accuracy": round(float(accuracy_score(y_out_val, y_pred)), 6),
                    "outer_precision_macro": round(
                        float(precision_score(y_out_val, y_pred, average="macro", zero_division=0)), 6
                    ),
                    "outer_recall_macro": round(
                        float(recall_score(y_out_val, y_pred, average="macro", zero_division=0)), 6
                    ),
                    "outer_f1_macro": round(
                        float(f1_score(y_out_val, y_pred, average="macro", zero_division=0)), 6
                    ),
                    "outer_roc_auc": round(auc_val, 6),
                    "best_inner_params_json": json.dumps(gs.best_params_, sort_keys=True),
                }
            )

            for idx_in_val, lid in enumerate(task["out_val_ids"]):
                oof_rows.append(
                    {
                        "model": spec.name,
                        "repeat": task["repeat"],
                        "outer_fold": task["outer_fold"],
                        "loan_id": int(lid),
                        "y_true": int(y_out_val.iloc[idx_in_val]),
                        "y_pred": int(y_pred[idx_in_val]),
                        "y_score": round(float(y_score[idx_in_val]), 6),
                    }
                )

        m_df = pd.DataFrame([r for r in nested_rows if r["model"] == spec.name])
        print(
            f"  [Nested CV] {spec.name:<26} outer F1_macro={m_df['outer_f1_macro'].mean():.4f} "
            f"+/- {m_df['outer_f1_macro'].std():.4f} | AUC={m_df['outer_roc_auc'].mean():.4f}"
        )

    res_df = pd.DataFrame(nested_rows)
    res_df.to_csv(RAW_RESULTS_DIR / "nested_cv_results.csv", index=False)
    pd.DataFrame(oof_rows).to_csv(
        RAW_RESULTS_DIR / "nested_cv_oof_predictions.csv", index=False
    )

    summary_df = (
        res_df.groupby("model", sort=False)
        .agg(
            n_outer_evaluations=("outer_f1_macro", "count"),
            accuracy_mean=("outer_accuracy", "mean"),
            accuracy_std=("outer_accuracy", "std"),
            precision_macro_mean=("outer_precision_macro", "mean"),
            precision_macro_std=("outer_precision_macro", "std"),
            recall_macro_mean=("outer_recall_macro", "mean"),
            recall_macro_std=("outer_recall_macro", "std"),
            f1_macro_mean=("outer_f1_macro", "mean"),
            f1_macro_std=("outer_f1_macro", "std"),
            roc_auc_mean=("outer_roc_auc", "mean"),
            roc_auc_std=("outer_roc_auc", "std"),
        )
        .reset_index()
    )
    summary_df.to_csv(RAW_RESULTS_DIR / "nested_cv_summary.csv", index=False)
    return res_df


if __name__ == "__main__":
    run_nested_cross_validation()
