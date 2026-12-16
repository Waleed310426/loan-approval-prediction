"""Stage 4 (C05): Fold-safe hyperparameter tuning on training splits only."""
from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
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
    load_seeds,
)
from src.s04_model_training import (
    ModelSpec,
    build_pipeline_for_spec,
    extract_positive_scores,
    get_nine_model_specs,
)


def load_kaggle_train_and_cv_splits() -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, list[tuple[np.ndarray, np.ndarray]]]:
    """Load training dataframe and deterministic 5-fold CV index splits."""
    kaggle_df = pd.read_csv(CLEANED_DATA_DIR / "kaggle_cleaned.csv")
    train_meta = pd.read_csv(SPLITS_DIR / "train_indices.csv")
    cv_df = pd.read_csv(SPLITS_DIR / "cv_fold_assignments.csv")

    train_df = kaggle_df.set_index("loan_id").loc[train_meta["loan_id"]].reset_index()
    id_to_pos = {int(lid): pos for pos, lid in enumerate(train_df["loan_id"].values)}

    cv_splits: list[tuple[np.ndarray, np.ndarray]] = []
    for fold_id in sorted(cv_df["fold"].unique()):
        f_sub = cv_df[cv_df["fold"] == fold_id]
        tr_ids = f_sub.loc[f_sub["role"] == "train", "loan_id"].values
        val_ids = f_sub.loc[f_sub["role"] == "val", "loan_id"].values
        tr_pos = np.array([id_to_pos[int(i)] for i in tr_ids], dtype=int)
        val_pos = np.array([id_to_pos[int(i)] for i in val_ids], dtype=int)
        assert set(tr_pos).isdisjoint(set(val_pos))
        cv_splits.append((tr_pos, val_pos))

    X_train = train_df[RAW_KAGGLE_FEATURE_COLUMNS].copy()
    y_train = train_df["y"].astype(int).copy()
    return X_train, y_train, train_df, cv_splits


def _clean_params(params: dict[str, Any]) -> dict[str, Any]:
    out = {}
    for k, v in params.items():
        if isinstance(v, (np.integer,)):
            out[k] = int(v)
        elif isinstance(v, (np.floating,)):
            out[k] = float(v)
        else:
            out[k] = v
    return out


def run_hyperparameter_tuning() -> dict[str, dict[str, Any]]:
    """Run GridSearchCV for all 9 models strictly inside training CV folds."""
    ensure_directories()
    seeds = load_seeds()
    X_train, y_train, train_df, cv_splits = load_kaggle_train_and_cv_splits()
    specs = get_nine_model_specs()

    search_rows = []
    cv_fold_rows = []
    best_hp_rows = []
    model_configs: dict[str, dict[str, Any]] = {}

    for spec in specs:
        pipe = build_pipeline_for_spec(spec)
        gs = GridSearchCV(
            estimator=pipe,
            param_grid=spec.param_grid,
            cv=cv_splits,
            scoring={
                "f1_macro": "f1_macro",
                "accuracy": "accuracy",
                "precision_macro": "precision_macro",
                "recall_macro": "recall_macro",
                "roc_auc": "roc_auc",
            },
            refit=PRIMARY_METRIC,
            n_jobs=-1,
            return_train_score=True,
        )
        gs.fit(X_train, y_train)

        best_idx = int(gs.best_index_)
        best_params = _clean_params(gs.best_params_)
        cv_res = gs.cv_results_

        # R08: All candidate combinations
        for idx, params in enumerate(cv_res["params"]):
            search_rows.append(
                {
                    "model": spec.name,
                    "candidate_index": idx,
                    "params_json": json.dumps(_clean_params(params), sort_keys=True),
                    "mean_cv_f1_macro": round(float(cv_res["mean_test_f1_macro"][idx]), 6),
                    "std_cv_f1_macro": round(float(cv_res["std_test_f1_macro"][idx]), 6),
                    "mean_cv_accuracy": round(float(cv_res["mean_test_accuracy"][idx]), 6),
                    "mean_cv_roc_auc": round(float(cv_res["mean_test_roc_auc"][idx]), 6),
                    "mean_train_f1_macro": round(float(cv_res["mean_train_f1_macro"][idx]), 6),
                    "rank_f1_macro": int(cv_res["rank_test_f1_macro"][idx]),
                    "is_selected": idx == best_idx,
                }
            )

        # R06: Per-fold detailed metrics for the selected best hyperparameter config
        for fold_id, (tr_pos, val_pos) in enumerate(cv_splits):
            fold_pipe = clone(gs.best_estimator_)
            fold_pipe.fit(X_train.iloc[tr_pos], y_train.iloc[tr_pos])
            y_val = y_train.iloc[val_pos].values
            y_pred = fold_pipe.predict(X_train.iloc[val_pos])
            y_score, _ = extract_positive_scores(fold_pipe, X_train.iloc[val_pos])
            try:
                auc_val = float(roc_auc_score(y_val, y_score))
            except ValueError:
                auc_val = 0.5

            cv_fold_rows.append(
                {
                    "model": spec.name,
                    "fold": fold_id,
                    "n_train": int(len(tr_pos)),
                    "n_val": int(len(val_pos)),
                    "accuracy": round(float(accuracy_score(y_val, y_pred)), 6),
                    "precision_macro": round(
                        float(precision_score(y_val, y_pred, average="macro", zero_division=0)), 6
                    ),
                    "recall_macro": round(
                        float(recall_score(y_val, y_pred, average="macro", zero_division=0)), 6
                    ),
                    "f1_macro": round(
                        float(f1_score(y_val, y_pred, average="macro", zero_division=0)), 6
                    ),
                    "f1_binary_approved": round(
                        float(f1_score(y_val, y_pred, pos_label=1, zero_division=0)), 6
                    ),
                    "roc_auc": round(auc_val, 6),
                    "seed": seeds["cv_seed"],
                }
            )

        # M02: Best hyperparameters table
        best_hp_rows.append(
            {
                "model": spec.name,
                "selection_metric": PRIMARY_METRIC,
                "best_cv_f1_macro": round(float(gs.best_score_), 6),
                "std_cv_f1_macro": round(float(cv_res["std_test_f1_macro"][best_idx]), 6),
                "best_cv_accuracy": round(float(cv_res["mean_test_accuracy"][best_idx]), 6),
                "best_cv_roc_auc": round(float(cv_res["mean_test_roc_auc"][best_idx]), 6),
                "selected_features": (
                    ",".join(spec.selected_columns)
                    if spec.selected_columns is not None
                    else "all_14_raw_and_engineered"
                ),
                "best_params_json": json.dumps(best_params, sort_keys=True),
            }
        )

        # M01: Full configuration JSON
        clf_step = gs.best_estimator_.named_steps["classifier"]
        model_configs[spec.name] = {
            "selected_columns": list(spec.selected_columns) if spec.selected_columns else "all",
            "scale_numeric": spec.scale_numeric,
            "best_pipeline_params": best_params,
            "classifier_get_params": {
                k: (v if isinstance(v, (str, int, float, bool, type(None))) else str(v))
                for k, v in clf_step.get_params().items()
            },
            "selection_metric": PRIMARY_METRIC,
            "decision_threshold": 0.5,
            "cv_seed": seeds["cv_seed"],
            "model_seed": seeds["models"][spec.name],
        }
        print(
            f"  [CV Tuned] {spec.name:<26} best {PRIMARY_METRIC}={gs.best_score_:.4f} | params={best_params}"
        )

    pd.DataFrame(search_rows).to_csv(
        RAW_RESULTS_DIR / "hyperparameter_search_results.csv", index=False
    )
    pd.DataFrame(cv_fold_rows).to_csv(
        RAW_RESULTS_DIR / "cross_validation_results.csv", index=False
    )
    pd.DataFrame(best_hp_rows).to_csv(
        RAW_RESULTS_DIR / "best_hyperparameters.csv", index=False
    )
    (RAW_RESULTS_DIR / "model_configurations.json").write_text(
        json.dumps(model_configs, indent=2), encoding="utf-8"
    )
    return model_configs


if __name__ == "__main__":
    run_hyperparameter_tuning()
