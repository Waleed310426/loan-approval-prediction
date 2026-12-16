"""Stage 5 (C13 + R16 + R18): Computational cost, tree rules export, and negative-assets sensitivity."""
from __future__ import annotations

import json
import pickle
import time
import tracemalloc

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.tree import export_text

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


def run_computational_cost(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_test: pd.DataFrame,
    model_configs: dict,
    timing_repeats: int,
) -> pd.DataFrame:
    """Measure fit/inference latency, peak tracemalloc memory, and serialized model size."""
    rows = []
    for spec in get_nine_model_specs():
        best_params = model_configs[spec.name]["best_pipeline_params"]
        fit_times = []
        pred_times_ms = []
        peak_train_mb = []
        peak_infer_mb = []
        serialized_kb = 0.0

        for rep in range(timing_repeats):
            pipe = build_pipeline_for_spec(spec)
            pipe.set_params(**best_params)

            tracemalloc.start()
            t0 = time.perf_counter()
            pipe.fit(X_train, y_train)
            t1 = time.perf_counter()
            _, peak_tr = tracemalloc.get_traced_memory()
            tracemalloc.stop()

            fit_times.append(t1 - t0)
            peak_train_mb.append(peak_tr / (1024.0 * 1024.0))

            tracemalloc.start()
            p0 = time.perf_counter()
            _ = pipe.predict(X_test)
            p1 = time.perf_counter()
            _, peak_in = tracemalloc.get_traced_memory()
            tracemalloc.stop()

            pred_times_ms.append((p1 - p0) * 1000.0)
            peak_infer_mb.append(peak_in / (1024.0 * 1024.0))

            if rep == 0:
                serialized_kb = len(pickle.dumps(pipe)) / 1024.0

        rows.append(
            {
                "model": spec.name,
                "timing_repeats": timing_repeats,
                "n_train": int(len(X_train)),
                "n_test": int(len(X_test)),
                "fit_time_sec_mean": round(float(np.mean(fit_times)), 6),
                "fit_time_sec_std": round(float(np.std(fit_times, ddof=1)), 6),
                "predict_batch_ms_mean": round(float(np.mean(pred_times_ms)), 4),
                "predict_batch_ms_std": round(float(np.std(pred_times_ms, ddof=1)), 4),
                "predict_per_sample_ms": round(float(np.mean(pred_times_ms)) / len(X_test), 6),
                "peak_train_tracemalloc_mb": round(float(np.mean(peak_train_mb)), 4),
                "peak_infer_tracemalloc_mb": round(float(np.mean(peak_infer_mb)), 4),
                "serialized_pipeline_kb": round(float(serialized_kb), 2),
            }
        )
        print(
            f"  [Cost] {spec.name:<26} fit={np.mean(fit_times):.4f}s | "
            f"infer={np.mean(pred_times_ms):.2f}ms | size={serialized_kb:.1f}KB"
        )

    df = pd.DataFrame(rows)
    df.to_csv(RAW_RESULTS_DIR / "computational_cost.csv", index=False)
    return df


def export_decision_tree_rules(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    model_configs: dict,
) -> None:
    """Export human-readable text rules in original feature units for all 3 tree models (R16)."""
    specs_by_name = {s.name: s for s in get_nine_model_specs()}
    tree_names = [
        "Score-only Decision Stump",
        "Score + Term Tree",
        "Shallow Decision Tree",
    ]
    blocks = [
        "Decision Tree Rules (Extracted from Full Training Set N=3415; Original Feature Units)",
        "Note: Classes are 0 = Rejected, 1 = Approved.",
        "=" * 80,
        "",
    ]

    for name in tree_names:
        spec = specs_by_name[name]
        pipe = build_pipeline_for_spec(spec)
        pipe.set_params(**model_configs[name]["best_pipeline_params"])
        pipe.fit(X_train, y_train)

        pre = pipe.named_steps["preprocess"]
        clf = pipe.named_steps["classifier"]
        feat_names = [f.split("__", 1)[-1] for f in pre.get_feature_names_out()]
        rules_str = export_text(clf, feature_names=feat_names, decimals=4)

        blocks.append(f"### Model: {name}")
        blocks.append(f"Best Params: {json.dumps(model_configs[name]['best_pipeline_params'])}")
        blocks.append(f"Depth: {clf.get_depth()} | Leaves: {clf.get_n_leaves()}")
        blocks.append(rules_str)
        blocks.append("-" * 80)
        blocks.append("")

    (RAW_RESULTS_DIR / "decision_tree_rules.txt").write_text(
        "\n".join(blocks), encoding="utf-8"
    )
    print("  [Rules] Exported decision_tree_rules.txt in original units.")


def run_negative_assets_sensitivity(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    cv_splits: list,
    model_configs: dict,
) -> pd.DataFrame:
    """Compare raw preservation vs clipping negative residential_assets_value at 0 (R18)."""
    specs_by_name = {s.name: s for s in get_nine_model_specs()}
    target_models = [
        "KNN",
        "Logistic Regression",
        "SVM",
        "Random Forest",
        "Shallow Decision Tree",
        "XGBoost",
    ]
    neg_test_mask = (X_test["residential_assets_value"] < 0).values
    rows = []

    for model_name in target_models:
        spec = specs_by_name[model_name]
        best_params = model_configs[model_name]["best_pipeline_params"]
        raw_preds = None
        raw_test_f1 = None
        raw_cv_f1 = None

        for clip_flag in [False, True]:
            rule = "clip_negative_assets_to_0" if clip_flag else "preserve_raw_negative_values"
            cv_f1s = []
            for tr_pos, val_pos in cv_splits:
                pipe = build_pipeline_for_spec(spec, clip_negative_assets=clip_flag)
                pipe.set_params(**best_params)
                pipe.fit(X_train.iloc[tr_pos], y_train.iloc[tr_pos])
                yp = pipe.predict(X_train.iloc[val_pos])
                cv_f1s.append(
                    float(f1_score(y_train.iloc[val_pos], yp, average="macro", zero_division=0))
                )

            full_pipe = build_pipeline_for_spec(spec, clip_negative_assets=clip_flag)
            full_pipe.set_params(**best_params)
            full_pipe.fit(X_train, y_train)
            yp_te = full_pipe.predict(X_test)
            ys_te, _ = extract_positive_scores(full_pipe, X_test)

            cv_mean = float(np.mean(cv_f1s))
            t_f1 = float(f1_score(y_test, yp_te, average="macro", zero_division=0))
            t_acc = float(accuracy_score(y_test, yp_te))
            t_auc = float(roc_auc_score(y_test, ys_te))

            if not clip_flag:
                raw_preds = yp_te
                raw_test_f1 = t_f1
                raw_cv_f1 = cv_mean
                changed_total = 0
                changed_neg = 0
            else:
                changed_total = int(np.sum(yp_te != raw_preds))
                changed_neg = int(np.sum(yp_te[neg_test_mask] != raw_preds[neg_test_mask]))

            rows.append(
                {
                    "model": model_name,
                    "handling_rule": rule,
                    "n_negative_test_rows": int(np.sum(neg_test_mask)),
                    "cv_f1_macro_mean": round(cv_mean, 6),
                    "test_accuracy": round(t_acc, 6),
                    "test_f1_macro": round(t_f1, 6),
                    "test_roc_auc": round(t_auc, 6),
                    "delta_cv_f1_vs_raw": round(cv_mean - raw_cv_f1, 6),
                    "delta_test_f1_vs_raw": round(t_f1 - raw_test_f1, 6),
                    "test_predictions_changed_total": changed_total,
                    "test_predictions_changed_in_negative_rows": changed_neg,
                }
            )

    df = pd.DataFrame(rows)
    df.to_csv(RAW_RESULTS_DIR / "negative_assets_sensitivity.csv", index=False)
    print("  [Sensitivity] Exported negative_assets_sensitivity.csv.")
    return df


def run_cost_rules_and_sensitivity() -> None:
    """Run C13 computational cost, R16 decision tree rules, and R18 negative-assets sensitivity."""
    ensure_directories()
    seeds = load_seeds()
    timing_repeats = seeds["protocol_parameters"]["timing_repeats"]
    model_configs = json.loads(
        (RAW_RESULTS_DIR / "model_configurations.json").read_text(encoding="utf-8")
    )

    X_train, y_train_s, _, cv_splits = load_kaggle_train_and_cv_splits()
    kaggle_df = pd.read_csv(CLEANED_DATA_DIR / "kaggle_cleaned.csv")
    test_meta = pd.read_csv(SPLITS_DIR / "test_indices.csv")
    test_df = kaggle_df.set_index("loan_id").loc[test_meta["loan_id"]].reset_index()
    X_test = test_df[RAW_KAGGLE_FEATURE_COLUMNS].copy()
    y_test = test_df["y"].astype(int).values

    run_computational_cost(X_train, y_train_s.values, X_test, model_configs, timing_repeats)
    export_decision_tree_rules(X_train, y_train_s.values, model_configs)
    run_negative_assets_sensitivity(
        X_train, y_train_s, X_test, y_test, cv_splits, model_configs
    )


if __name__ == "__main__":
    run_cost_rules_and_sensitivity()
