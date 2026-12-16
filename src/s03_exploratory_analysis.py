"""Stage 3 (C03): Leak-free exploratory data analysis exported as reproducible CSVs."""
from __future__ import annotations

import pandas as pd

from src.config import CLEANED_DATA_DIR, RAW_RESULTS_DIR, SPLITS_DIR, ensure_directories
from src.s02_data_preprocessing import KAGGLE_ALL_NUMERIC_COLS, KaggleFeatureEngineer


def run_exploratory_analysis() -> None:
    """Compute numeric EDA summaries on the training split (zero test-set peeking)."""
    ensure_directories()
    kaggle_df = pd.read_csv(CLEANED_DATA_DIR / "kaggle_cleaned.csv")
    train_ids = pd.read_csv(SPLITS_DIR / "train_indices.csv")["loan_id"]
    train_df = kaggle_df[kaggle_df["loan_id"].isin(train_ids)].copy()

    # Apply row-wise feature engineering strictly for descriptive EDA
    fe = KaggleFeatureEngineer(include_engineered=True)
    train_fe = fe.transform(train_df)

    # 1. Target distribution (full overview + train split)
    target_rows = []
    for scope, sub in [("full_dataset_overview", kaggle_df), ("train_split_only", train_df)]:
        vc = sub["loan_status"].value_counts()
        total = len(sub)
        for status, count in vc.items():
            target_rows.append(
                {
                    "scope": scope,
                    "loan_status": status,
                    "count": int(count),
                    "percentage": round(count / total * 100.0, 4),
                    "total_n": int(total),
                }
            )
    pd.DataFrame(target_rows).to_csv(
        RAW_RESULTS_DIR / "eda_target_distribution.csv", index=False
    )

    # 2. Numeric summary by status on training split
    num_rows = []
    for col in KAGGLE_ALL_NUMERIC_COLS:
        for status in ["Approved", "Rejected"]:
            s = train_fe.loc[train_fe["loan_status"] == status, col]
            q1, q3 = float(s.quantile(0.25)), float(s.quantile(0.75))
            iqr = q3 - q1
            outliers = int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum())
            num_rows.append(
                {
                    "feature": col,
                    "loan_status": status,
                    "n": int(len(s)),
                    "mean": round(float(s.mean()), 4),
                    "std": round(float(s.std()), 4),
                    "min": round(float(s.min()), 4),
                    "q25": round(q1, 4),
                    "median": round(float(s.median()), 4),
                    "q75": round(q3, 4),
                    "max": round(float(s.max()), 4),
                    "iqr_outliers": outliers,
                }
            )
    pd.DataFrame(num_rows).to_csv(
        RAW_RESULTS_DIR / "eda_numeric_summary_train.csv", index=False
    )

    # 3. Categorical summary on training split
    cat_rows = []
    for cat_col in ["education", "self_employed"]:
        ct = pd.crosstab(train_fe[cat_col], train_fe["loan_status"])
        for level, row in ct.iterrows():
            app = int(row.get("Approved", 0))
            rej = int(row.get("Rejected", 0))
            tot = app + rej
            cat_rows.append(
                {
                    "feature": cat_col,
                    "level": level,
                    "approved_count": app,
                    "rejected_count": rej,
                    "total_count": tot,
                    "approval_rate": round(app / tot, 6) if tot > 0 else 0.0,
                }
            )
    pd.DataFrame(cat_rows).to_csv(
        RAW_RESULTS_DIR / "eda_categorical_summary_train.csv", index=False
    )

    # 4. Correlation matrix on training split
    corr = train_fe[KAGGLE_ALL_NUMERIC_COLS + ["y"]].corr()
    corr.to_csv(RAW_RESULTS_DIR / "eda_correlation_matrix_train.csv")

    print("Stage 3 EDA CSV summaries exported (computed strictly on train split where modeling applies).")


if __name__ == "__main__":
    run_exploratory_analysis()
