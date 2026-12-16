"""Stage 5 (C08): Paired McNemar tests (Holm-corrected) and Bootstrap Confidence Intervals."""
from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from statsmodels.stats.contingency_tables import mcnemar
from statsmodels.stats.multitest import multipletests

from src.config import NINE_MODEL_NAMES, RAW_RESULTS_DIR, ensure_directories, load_seeds


def _slug(name: str) -> str:
    return name.lower().replace(" ", "_").replace("+", "plus").replace("-", "_")


def bootstrap_ci_metric(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: np.ndarray,
    metric_name: str,
    n_resamples: int,
    seed: int,
) -> tuple[float, float, float]:
    """Compute point estimate and 95% stratified-free percentile bootstrap CI."""
    rng = np.random.default_rng(seed)
    n = len(y_true)

    def _calc(yt, yp, ys) -> float:
        if metric_name == "accuracy":
            return float(accuracy_score(yt, yp))
        if metric_name == "f1_macro":
            return float(f1_score(yt, yp, average="macro", zero_division=0))
        if metric_name == "roc_auc":
            if len(np.unique(yt)) < 2:
                return float("nan")
            return float(roc_auc_score(yt, ys))
        raise ValueError(metric_name)

    point = _calc(y_true, y_pred, y_score)
    vals = []
    for _ in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        v = _calc(y_true[idx], y_pred[idx], y_score[idx])
        if not np.isnan(v):
            vals.append(v)

    lo = float(np.percentile(vals, 2.5)) if vals else float("nan")
    hi = float(np.percentile(vals, 97.5)) if vals else float("nan")
    return point, lo, hi


def run_statistical_analysis() -> None:
    """Compute pairwise McNemar tests with Holm adjustment and 95% Bootstrap CIs."""
    ensure_directories()
    seeds = load_seeds()
    proto = seeds["protocol_parameters"]

    preds_df = pd.read_csv(RAW_RESULTS_DIR / "test_predictions.csv")
    probs_df = pd.read_csv(RAW_RESULTS_DIR / "prediction_probabilities.csv")
    y_true = preds_df["y_true"].astype(int).values

    # 1. Pairwise McNemar tests across all 36 pairs of the 9 models (R13)
    stat_rows = []
    for m1, m2 in combinations(NINE_MODEL_NAMES, 2):
        p1 = preds_df[f"pred_{_slug(m1)}"].astype(int).values
        p2 = preds_df[f"pred_{_slug(m2)}"].astype(int).values
        c1 = p1 == y_true
        c2 = p2 == y_true

        n11 = int(np.sum(c1 & c2))
        n10 = int(np.sum(c1 & ~c2))
        n01 = int(np.sum(~c1 & c2))
        n00 = int(np.sum(~c1 & ~c2))

        discordant = n10 + n01
        table = [[n11, n10], [n01, n00]]
        use_exact = discordant < 25
        res = mcnemar(table, exact=use_exact, correction=not use_exact)

        acc1 = float(np.mean(c1))
        acc2 = float(np.mean(c2))
        stat_rows.append(
            {
                "model_a": m1,
                "model_b": m2,
                "n_test": int(len(y_true)),
                "n11_both_correct": n11,
                "n10_a_only_correct": n10,
                "n01_b_only_correct": n01,
                "n00_both_wrong": n00,
                "discordant_total": discordant,
                "test_variant": "exact_binomial" if use_exact else "chi2_continuity_corrected",
                "statistic": round(float(res.statistic), 6),
                "p_raw": float(res.pvalue),
                "acc_a": round(acc1, 6),
                "acc_b": round(acc2, 6),
                "acc_diff_a_minus_b": round(acc1 - acc2, 6),
            }
        )

    stat_df = pd.DataFrame(stat_rows)
    reject, p_holm, _, _ = multipletests(stat_df["p_raw"].values, alpha=0.05, method="holm")
    stat_df["p_holm"] = p_holm
    stat_df["significant_holm_0_05"] = reject
    stat_df["comparison_family"] = "all_36_model_pairs_held_out_test"
    stat_df.to_csv(RAW_RESULTS_DIR / "statistical_tests.csv", index=False)

    # 2. Bootstrap 95% confidence intervals for all 9 models (R14)
    ci_rows = []
    for model_name in NINE_MODEL_NAMES:
        y_pred = preds_df[f"pred_{_slug(model_name)}"].astype(int).values
        y_score = probs_df[f"prob_{_slug(model_name)}"].astype(float).values
        for metric_name in ["accuracy", "f1_macro", "roc_auc"]:
            point, lo, hi = bootstrap_ci_metric(
                y_true=y_true,
                y_pred=y_pred,
                y_score=y_score,
                metric_name=metric_name,
                n_resamples=proto["bootstrap_resamples"],
                seed=seeds["bootstrap_seed"],
            )
            ci_rows.append(
                {
                    "model": model_name,
                    "group": "overall_test_set",
                    "metric": metric_name,
                    "point_estimate": round(point, 6),
                    "ci_lower_95": round(lo, 6),
                    "ci_upper_95": round(hi, 6),
                    "method": "percentile_bootstrap",
                    "n_resamples": int(proto["bootstrap_resamples"]),
                    "seed": int(seeds["bootstrap_seed"]),
                }
            )

    pd.DataFrame(ci_rows).to_csv(
        RAW_RESULTS_DIR / "confidence_intervals.csv", index=False
    )
    print(
        f"Stage 5 Statistical Analysis complete: {len(stat_df)} McNemar pairs (Holm-adjusted), "
        f"{len(ci_rows)} Bootstrap CIs."
    )


if __name__ == "__main__":
    run_statistical_analysis()
