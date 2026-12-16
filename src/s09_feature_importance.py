"""Stage 5 (C09): Multi-model Permutation Feature Importance."""
from __future__ import annotations

import json

import pandas as pd
from sklearn.inspection import permutation_importance

from src.config import (
    CLEANED_DATA_DIR,
    PRIMARY_METRIC,
    RAW_KAGGLE_FEATURE_COLUMNS,
    RAW_RESULTS_DIR,
    SPLITS_DIR,
    ensure_directories,
    load_seeds,
)
from src.s04_model_training import build_pipeline_for_spec, get_nine_model_specs

FULL_FEATURE_EXPLAINABILITY_MODELS = [
    "KNN",
    "Logistic Regression",
    "SVM",
    "Random Forest",
    "Shallow Decision Tree",
    "XGBoost",
]


def run_feature_importance() -> pd.DataFrame:
    """Compute permutation importance (30 repeats) over raw features for 6 full-feature models."""
    ensure_directories()
    seeds = load_seeds()
    proto = seeds["protocol_parameters"]
    model_configs = json.loads(
        (RAW_RESULTS_DIR / "model_configurations.json").read_text(encoding="utf-8")
    )

    kaggle_df = pd.read_csv(CLEANED_DATA_DIR / "kaggle_cleaned.csv")
    train_meta = pd.read_csv(SPLITS_DIR / "train_indices.csv")
    test_meta = pd.read_csv(SPLITS_DIR / "test_indices.csv")

    train_df = kaggle_df.set_index("loan_id").loc[train_meta["loan_id"]].reset_index()
    test_df = kaggle_df.set_index("loan_id").loc[test_meta["loan_id"]].reset_index()

    X_train = train_df[RAW_KAGGLE_FEATURE_COLUMNS].copy()
    y_train = train_df["y"].astype(int).values
    X_test = test_df[RAW_KAGGLE_FEATURE_COLUMNS].copy()
    y_test = test_df["y"].astype(int).values

    specs_by_name = {s.name: s for s in get_nine_model_specs()}
    rows = []

    for model_name in FULL_FEATURE_EXPLAINABILITY_MODELS:
        spec = specs_by_name[model_name]
        pipe = build_pipeline_for_spec(spec)
        pipe.set_params(**model_configs[model_name]["best_pipeline_params"])
        pipe.fit(X_train, y_train)

        perm = permutation_importance(
            estimator=pipe,
            X=X_test,
            y=y_test,
            scoring=PRIMARY_METRIC,
            n_repeats=proto["permutation_repeats"],
            random_state=seeds["permutation_importance_seed"],
            n_jobs=-1,
        )
        for idx, feat in enumerate(RAW_KAGGLE_FEATURE_COLUMNS):
            rows.append(
                {
                    "model": model_name,
                    "feature": feat,
                    "eval_split": "held_out_test_854",
                    "metric": PRIMARY_METRIC,
                    "n_repeats": int(proto["permutation_repeats"]),
                    "seed": int(seeds["permutation_importance_seed"]),
                    "importance_mean": round(float(perm.importances_mean[idx]), 6),
                    "importance_std": round(float(perm.importances_std[idx]), 6),
                }
            )
        top_idx = int(perm.importances_mean.argmax())
        print(
            f"  [Permutation] {model_name:<24} top={RAW_KAGGLE_FEATURE_COLUMNS[top_idx]} "
            f"(mean_drop={perm.importances_mean[top_idx]:.4f})"
        )

    out_df = pd.DataFrame(rows)
    out_df.to_csv(RAW_RESULTS_DIR / "permutation_importance.csv", index=False)
    return out_df


if __name__ == "__main__":
    run_feature_importance()
