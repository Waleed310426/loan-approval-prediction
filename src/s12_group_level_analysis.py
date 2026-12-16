"""Stage 5 (C12): Subgroup predictive performance evaluation across education & self_employed."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.config import (
    CLEANED_DATA_DIR,
    NINE_MODEL_NAMES,
    RAW_RESULTS_DIR,
    SPLITS_DIR,
    ensure_directories,
    load_seeds,
)
from src.s08_statistical_analysis import bootstrap_ci_metric


def _slug(name: str) -> str:
    return name.lower().replace(" ", "_").replace("+", "plus").replace("-", "_")


def run_group_level_analysis() -> pd.DataFrame:
    """Evaluate subgroup confusion counts, metrics, and 95% CIs on the held-out test set."""
    ensure_directories()
    seeds = load_seeds()
    proto = seeds["protocol_parameters"]

    kaggle_df = pd.read_csv(CLEANED_DATA_DIR / "kaggle_cleaned.csv")
    test_meta = pd.read_csv(SPLITS_DIR / "test_indices.csv")
    test_df = kaggle_df.set_index("loan_id").loc[test_meta["loan_id"]].reset_index()

    preds_df = pd.read_csv(RAW_RESULTS_DIR / "test_predictions.csv")
    probs_df = pd.read_csv(RAW_RESULTS_DIR / "prediction_probabilities.csv")
    assert (test_df["loan_id"].values == preds_df["loan_id"].values).all()

    rows = []
    for group_col in ["education", "self_employed"]:
        for group_val in sorted(test_df[group_col].unique()):
            mask = (test_df[group_col] == group_val).values
            yt = preds_df.loc[mask, "y_true"].astype(int).values
            n_sub = int(len(yt))

            for model_name in NINE_MODEL_NAMES:
                yp = preds_df.loc[mask, f"pred_{_slug(model_name)}"].astype(int).values
                ys = probs_df.loc[mask, f"prob_{_slug(model_name)}"].astype(float).values
                tn, fp, fn, tp = confusion_matrix(yt, yp, labels=[0, 1]).ravel()

                acc = float(accuracy_score(yt, yp))
                prec_m = float(precision_score(yt, yp, average="macro", zero_division=0))
                rec_m = float(recall_score(yt, yp, average="macro", zero_division=0))
                f1_m = float(f1_score(yt, yp, average="macro", zero_division=0))
                try:
                    auc = float(roc_auc_score(yt, ys))
                except ValueError:
                    auc = float("nan")

                _, f1_lo, f1_hi = bootstrap_ci_metric(
                    yt, yp, ys, "f1_macro", proto["bootstrap_resamples"], seeds["bootstrap_seed"]
                )

                rows.append(
                    {
                        "model": model_name,
                        "group_column": group_col,
                        "group_value": group_val,
                        "denominator_n": n_sub,
                        "tn": int(tn),
                        "fp": int(fp),
                        "fn": int(fn),
                        "tp": int(tp),
                        "true_approval_rate": round(float(np.mean(yt)), 6),
                        "pred_approval_rate": round(float(np.mean(yp)), 6),
                        "accuracy": round(acc, 6),
                        "precision_macro": round(prec_m, 6),
                        "recall_macro": round(rec_m, 6),
                        "f1_macro": round(f1_m, 6),
                        "f1_macro_ci_lower_95": round(f1_lo, 6),
                        "f1_macro_ci_upper_95": round(f1_hi, 6),
                        "roc_auc": round(auc, 6) if not np.isnan(auc) else np.nan,
                        "scope_note": "Subgroup evaluation on held-out test set; descriptive only, not a global fairness claim.",
                    }
                )

    out_df = pd.DataFrame(rows)
    out_df.to_csv(RAW_RESULTS_DIR / "group_level_results.csv", index=False)
    print(f"Stage 5 Group-Level Analysis complete: {len(out_df)} subgroup evaluations.")
    return out_df


if __name__ == "__main__":
    run_group_level_analysis()
