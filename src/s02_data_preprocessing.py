"""Stage 3 (C02): Zero-leakage preprocessing pipelines and deterministic split generation."""
from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTENC
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    CLEANED_DATA_DIR,
    ENGINEERED_FEATURES,
    KAGGLE_CATEGORICAL_COLS,
    RAW_KAGGLE_FEATURE_COLUMNS,
    SPLITS_DIR,
    ensure_directories,
    load_seeds,
)
from src.s01_data_validation import UCI_CATEGORICAL_COLS, UCI_CONTINUOUS_COLS

KAGGLE_NUMERIC_RAW_COLS = [
    c for c in RAW_KAGGLE_FEATURE_COLUMNS if c not in KAGGLE_CATEGORICAL_COLS
]
KAGGLE_ALL_NUMERIC_COLS = KAGGLE_NUMERIC_RAW_COLS + ENGINEERED_FEATURES


class KaggleFeatureEngineer(BaseEstimator, TransformerMixin):
    """Row-wise deterministic feature engineering with zero cross-row state.

    Computes total_assets, loan_to_income, and asset_coverage inside a Pipeline
    without fitting any statistics across rows.
    """

    def __init__(
        self,
        include_engineered: bool = True,
        clip_negative_assets: bool = False,
        selected_columns: Sequence[str] | None = None,
    ) -> None:
        self.include_engineered = include_engineered
        self.clip_negative_assets = clip_negative_assets
        self.selected_columns = selected_columns

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> "KaggleFeatureEngineer":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        if self.clip_negative_assets and "residential_assets_value" in df.columns:
            df["residential_assets_value"] = df["residential_assets_value"].clip(lower=0)

        if self.include_engineered:
            df["total_assets"] = (
                df["residential_assets_value"]
                + df["commercial_assets_value"]
                + df["luxury_assets_value"]
                + df["bank_asset_value"]
            )
            df["loan_to_income"] = df["loan_amount"] / (df["income_annum"] + 1.0)
            df["asset_coverage"] = df["total_assets"] / (df["loan_amount"] + 1.0)

        if self.selected_columns is not None:
            cols = [c for c in self.selected_columns if c in df.columns]
            df = df[cols]
        return df


def build_kaggle_preprocessor(
    numeric_cols: Sequence[str] | None = None,
    categorical_cols: Sequence[str] | None = None,
    scale_numeric: bool = True,
) -> ColumnTransformer:
    """Create a fold-safe ColumnTransformer for Kaggle features."""
    num_cols = list(numeric_cols) if numeric_cols is not None else list(KAGGLE_ALL_NUMERIC_COLS)
    cat_cols = list(categorical_cols) if categorical_cols is not None else list(KAGGLE_CATEGORICAL_COLS)

    num_steps: list[tuple[str, object]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))
    num_pipe = Pipeline(num_steps)

    cat_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    transformers = []
    if num_cols:
        transformers.append(("num", num_pipe, num_cols))
    if cat_cols:
        transformers.append(("cat", cat_pipe, cat_cols))

    return ColumnTransformer(transformers=transformers, remainder="drop")


def build_kaggle_model_pipeline(
    estimator: BaseEstimator,
    use_smote_nc: bool = False,
    smote_seed: int = 42,
    include_engineered: bool = True,
    clip_negative_assets: bool = False,
    selected_columns: Sequence[str] | None = None,
    scale_numeric: bool = True,
) -> Pipeline | ImbPipeline:
    """Assemble an end-to-end leak-free Pipeline for a Kaggle classifier.

    When use_smote_nc=True, SMOTE-NC runs *after* imputation/encoding inside the
    training fold only (via imblearn.pipeline.Pipeline), never touching validation/test data.
    """
    if selected_columns is not None:
        selected_set = set(selected_columns)
        all_num = [c for c in KAGGLE_ALL_NUMERIC_COLS if c in selected_set]
        all_cat = [c for c in KAGGLE_CATEGORICAL_COLS if c in selected_set]
    else:
        all_num = list(KAGGLE_ALL_NUMERIC_COLS) if include_engineered else list(KAGGLE_NUMERIC_RAW_COLS)
        all_cat = list(KAGGLE_CATEGORICAL_COLS)

    feat_eng = KaggleFeatureEngineer(
        include_engineered=include_engineered,
        clip_negative_assets=clip_negative_assets,
        selected_columns=selected_columns,
    )
    preprocessor = build_kaggle_preprocessor(
        numeric_cols=all_num,
        categorical_cols=all_cat,
        scale_numeric=scale_numeric,
    )

    if use_smote_nc and all_cat:
        # ColumnTransformer outputs numeric columns first, then one-hot categorical columns
        # At least 2 OHE cols per binary feature; mark all post-OHE categorical indices
        n_num = len(all_num)
        cat_indices = list(range(n_num, n_num + 2 * len(all_cat)))
        return ImbPipeline(
            steps=[
                ("features", feat_eng),
                ("preprocess", preprocessor),
                ("smote_nc", SMOTENC(categorical_features=cat_indices, random_state=smote_seed)),
                ("classifier", estimator),
            ]
        )

    return Pipeline(
        steps=[
            ("features", feat_eng),
            ("preprocess", preprocessor),
            ("classifier", estimator),
        ]
    )


def build_uci_preprocessor(scale_numeric: bool = True) -> ColumnTransformer:
    """Create a fold-safe ColumnTransformer for official UCI Credit Approval features."""
    num_steps: list[tuple[str, object]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))
    num_pipe = Pipeline(num_steps)

    cat_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, list(UCI_CONTINUOUS_COLS)),
            ("cat", cat_pipe, list(UCI_CATEGORICAL_COLS)),
        ],
        remainder="drop",
    )


def build_uci_model_pipeline(
    estimator: BaseEstimator,
    scale_numeric: bool = True,
) -> Pipeline:
    """Assemble an end-to-end leak-free Pipeline for UCI Credit Approval."""
    return Pipeline(
        steps=[
            ("preprocess", build_uci_preprocessor(scale_numeric=scale_numeric)),
            ("classifier", estimator),
        ]
    )


def generate_and_save_splits() -> dict[str, int]:
    """Generate and persist deterministic train/test, CV, Nested CV, and UCI splits (S01-S06)."""
    ensure_directories()
    seeds = load_seeds()
    proto = seeds["protocol_parameters"]

    kaggle_df = pd.read_csv(CLEANED_DATA_DIR / "kaggle_cleaned.csv")
    uci_df = pd.read_csv(CLEANED_DATA_DIR / "uci_cleaned.csv")

    # S01 & S02: Stratified 80/20 split on raw cleaned Kaggle dataset
    train_idx, test_idx = train_test_split(
        np.arange(len(kaggle_df)),
        test_size=proto["test_size"],
        stratify=kaggle_df["y"].values,
        random_state=seeds["train_test_split_seed"],
    )
    train_idx = np.sort(train_idx)
    test_idx = np.sort(test_idx)

    assert len(set(train_idx).intersection(set(test_idx))) == 0, "Train/test index overlap!"

    train_meta = pd.DataFrame(
        {
            "row_index": train_idx,
            "loan_id": kaggle_df.iloc[train_idx]["loan_id"].values,
            "y": kaggle_df.iloc[train_idx]["y"].values,
            "loan_status": kaggle_df.iloc[train_idx]["loan_status"].values,
        }
    )
    test_meta = pd.DataFrame(
        {
            "row_index": test_idx,
            "loan_id": kaggle_df.iloc[test_idx]["loan_id"].values,
            "y": kaggle_df.iloc[test_idx]["y"].values,
            "loan_status": kaggle_df.iloc[test_idx]["loan_status"].values,
        }
    )
    assert set(train_meta["loan_id"]).isdisjoint(set(test_meta["loan_id"])), "loan_id overlap!"

    train_meta.to_csv(SPLITS_DIR / "train_indices.csv", index=False)
    test_meta.to_csv(SPLITS_DIR / "test_indices.csv", index=False)

    # S03: 5-fold stratified CV strictly inside train_indices
    skf = StratifiedKFold(
        n_splits=proto["cv_folds"],
        shuffle=True,
        random_state=seeds["cv_seed"],
    )
    cv_rows = []
    y_train = train_meta["y"].values
    for fold_id, (tr_pos, val_pos) in enumerate(skf.split(train_idx, y_train)):
        for pos in tr_pos:
            cv_rows.append(
                {
                    "fold": fold_id,
                    "row_index": int(train_meta.iloc[pos]["row_index"]),
                    "loan_id": int(train_meta.iloc[pos]["loan_id"]),
                    "role": "train",
                    "y": int(train_meta.iloc[pos]["y"]),
                }
            )
        for pos in val_pos:
            cv_rows.append(
                {
                    "fold": fold_id,
                    "row_index": int(train_meta.iloc[pos]["row_index"]),
                    "loan_id": int(train_meta.iloc[pos]["loan_id"]),
                    "role": "val",
                    "y": int(train_meta.iloc[pos]["y"]),
                }
            )
    pd.DataFrame(cv_rows).to_csv(SPLITS_DIR / "cv_fold_assignments.csv", index=False)

    # S04 & S05: Repeated Stratified Nested CV strictly inside train_indices
    outer_rskf = RepeatedStratifiedKFold(
        n_splits=proto["nested_outer_folds"],
        n_repeats=proto["nested_outer_repeats"],
        random_state=seeds["nested_outer_cv_seed"],
    )
    outer_rows = []
    inner_rows = []
    for split_idx, (out_tr_pos, out_val_pos) in enumerate(outer_rskf.split(train_idx, y_train)):
        repeat_id = split_idx // proto["nested_outer_folds"]
        outer_fold_id = split_idx % proto["nested_outer_folds"]

        for pos in out_tr_pos:
            outer_rows.append(
                {
                    "repeat": repeat_id,
                    "outer_fold": outer_fold_id,
                    "row_index": int(train_meta.iloc[pos]["row_index"]),
                    "loan_id": int(train_meta.iloc[pos]["loan_id"]),
                    "role": "outer_train",
                    "y": int(train_meta.iloc[pos]["y"]),
                }
            )
        for pos in out_val_pos:
            outer_rows.append(
                {
                    "repeat": repeat_id,
                    "outer_fold": outer_fold_id,
                    "row_index": int(train_meta.iloc[pos]["row_index"]),
                    "loan_id": int(train_meta.iloc[pos]["loan_id"]),
                    "role": "outer_val",
                    "y": int(train_meta.iloc[pos]["y"]),
                }
            )

        inner_skf = StratifiedKFold(
            n_splits=proto["nested_inner_folds"],
            shuffle=True,
            random_state=seeds["nested_inner_cv_seed"] + split_idx,
        )
        y_outer_train = y_train[out_tr_pos]
        for inner_fold_id, (in_tr_rel, in_val_rel) in enumerate(
            inner_skf.split(out_tr_pos, y_outer_train)
        ):
            for rel in in_tr_rel:
                pos = out_tr_pos[rel]
                inner_rows.append(
                    {
                        "repeat": repeat_id,
                        "outer_fold": outer_fold_id,
                        "inner_fold": inner_fold_id,
                        "row_index": int(train_meta.iloc[pos]["row_index"]),
                        "loan_id": int(train_meta.iloc[pos]["loan_id"]),
                        "role": "inner_train",
                        "y": int(train_meta.iloc[pos]["y"]),
                    }
                )
            for rel in in_val_rel:
                pos = out_tr_pos[rel]
                inner_rows.append(
                    {
                        "repeat": repeat_id,
                        "outer_fold": outer_fold_id,
                        "inner_fold": inner_fold_id,
                        "row_index": int(train_meta.iloc[pos]["row_index"]),
                        "loan_id": int(train_meta.iloc[pos]["loan_id"]),
                        "role": "inner_val",
                        "y": int(train_meta.iloc[pos]["y"]),
                    }
                )

    pd.DataFrame(outer_rows).to_csv(SPLITS_DIR / "nested_outer_folds.csv", index=False)
    pd.DataFrame(inner_rows).to_csv(SPLITS_DIR / "nested_inner_folds.csv", index=False)

    # S06: Independent UCI 5-fold CV + 80/20 holdout assignments
    uci_tr_idx, uci_te_idx = train_test_split(
        np.arange(len(uci_df)),
        test_size=proto["test_size"],
        stratify=uci_df["y"].values,
        random_state=seeds["uci_cv_seed"],
    )
    uci_tr_idx = np.sort(uci_tr_idx)
    uci_te_idx = np.sort(uci_te_idx)
    assert set(uci_tr_idx).isdisjoint(set(uci_te_idx))

    uci_holdout_rows = []
    for pos in uci_tr_idx:
        uci_holdout_rows.append(
            {
                "row_index": int(pos),
                "uci_id": int(uci_df.iloc[pos]["uci_id"]),
                "split": "train",
                "y": int(uci_df.iloc[pos]["y"]),
            }
        )
    for pos in uci_te_idx:
        uci_holdout_rows.append(
            {
                "row_index": int(pos),
                "uci_id": int(uci_df.iloc[pos]["uci_id"]),
                "split": "test",
                "y": int(uci_df.iloc[pos]["y"]),
            }
        )
    pd.DataFrame(uci_holdout_rows).to_csv(
        SPLITS_DIR / "uci_holdout_split.csv", index=False
    )

    uci_skf = StratifiedKFold(
        n_splits=proto["cv_folds"],
        shuffle=True,
        random_state=seeds["uci_cv_seed"],
    )
    uci_fold_rows = []
    for fold_id, (tr_pos, val_pos) in enumerate(
        uci_skf.split(np.arange(len(uci_df)), uci_df["y"].values)
    ):
        for pos in tr_pos:
            uci_fold_rows.append(
                {
                    "fold": fold_id,
                    "row_index": int(pos),
                    "uci_id": int(uci_df.iloc[pos]["uci_id"]),
                    "role": "train",
                    "y": int(uci_df.iloc[pos]["y"]),
                }
            )
        for pos in val_pos:
            uci_fold_rows.append(
                {
                    "fold": fold_id,
                    "row_index": int(pos),
                    "uci_id": int(uci_df.iloc[pos]["uci_id"]),
                    "role": "val",
                    "y": int(uci_df.iloc[pos]["y"]),
                }
            )
    pd.DataFrame(uci_fold_rows).to_csv(
        SPLITS_DIR / "uci_fold_assignments.csv", index=False
    )

    summary = {
        "kaggle_train_rows": len(train_meta),
        "kaggle_test_rows": len(test_meta),
        "cv_assignment_rows": len(cv_rows),
        "nested_outer_rows": len(outer_rows),
        "nested_inner_rows": len(inner_rows),
        "uci_fold_rows": len(uci_fold_rows),
    }
    print("Stage 3 Splits generated successfully:", summary)
    return summary


if __name__ == "__main__":
    generate_and_save_splits()
