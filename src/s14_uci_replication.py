"""Stage 4 (C14): Independent replication experiment on official UCI Credit Approval dataset."""
from __future__ import annotations

import json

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
from sklearn.model_selection import GridSearchCV

from src.config import (
    CLEANED_DATA_DIR,
    PRIMARY_METRIC,
    RAW_RESULTS_DIR,
    SPLITS_DIR,
    ensure_directories,
    load_seeds,
)
from src.s01_data_validation import UCI_CATEGORICAL_COLS, UCI_CONTINUOUS_COLS
from src.s04_model_training import (
    build_uci_pipeline_for_spec,
    extract_positive_scores,
    get_nine_model_specs,
)

UCI_FEATURE_COLS = UCI_CONTINUOUS_COLS + UCI_CATEGORICAL_COLS


def _slug(name: str) -> str:
    return name.lower().replace(" ", "_").replace("+", "plus").replace("-", "_")


def run_uci_replication() -> pd.DataFrame:
    """Run independent 5-fold CV and 80/20 holdout evaluation on UCI Credit Approval (690x16)."""
    ensure_directories()
    seeds = load_seeds()
    uci_df = pd.read_csv(CLEANED_DATA_DIR / "uci_cleaned.csv")
    cv_df = pd.read_csv(SPLITS_DIR / "uci_fold_assignments.csv")
    holdout_df = pd.read_csv(SPLITS_DIR / "uci_holdout_split.csv")

    id_to_pos = {int(uid): pos for pos, uid in enumerate(uci_df["uci_id"].values)}
    X_all = uci_df[UCI_FEATURE_COLS].copy()
    y_all = uci_df["y"].astype(int).copy()

    cv_splits = []
    for fold_id in sorted(cv_df["fold"].unique()):
        f_sub = cv_df[cv_df["fold"] == fold_id]
        tr_pos = np.array(
            [id_to_pos[int(i)] for i in f_sub.loc[f_sub["role"] == "train", "uci_id"].values],
            dtype=int,
        )
        val_pos = np.array(
            [id_to_pos[int(i)] for i in f_sub.loc[f_sub["role"] == "val", "uci_id"].values],
            dtype=int,
        )
        assert set(tr_pos).isdisjoint(set(val_pos))
        cv_splits.append((tr_pos, val_pos))

    tr_hold_ids = holdout_df.loc[holdout_df["split"] == "train", "uci_id"].values
    te_hold_ids = holdout_df.loc[holdout_df["split"] == "test", "uci_id"].values
    tr_hold_pos = np.array([id_to_pos[int(i)] for i in tr_hold_ids], dtype=int)
    te_hold_pos = np.array([id_to_pos[int(i)] for i in te_hold_ids], dtype=int)
    assert set(tr_hold_pos).isdisjoint(set(te_hold_pos))

    X_hold_tr, y_hold_tr = X_all.iloc[tr_hold_pos], y_all.iloc[tr_hold_pos]
    X_hold_te, y_hold_te = X_all.iloc[te_hold_pos], y_all.iloc[te_hold_pos]

    bench_rows = []
    fold_rows = []
    preds_table = pd.DataFrame(
        {
            "uci_id": uci_df.iloc[te_hold_pos]["uci_id"].values,
            "y_true": y_hold_te.values,
            "class_true": uci_df.iloc[te_hold_pos]["A16"].values,
        }
    )
    probs_table = pd.DataFrame(
        {
            "uci_id": uci_df.iloc[te_hold_pos]["uci_id"].values,
            "y_true": y_hold_te.values,
            "positive_class_label": "+",
        }
    )
    uci_configs: dict[str, dict] = {}

    for spec in get_nine_model_specs():
        if not spec.applicable_to_uci:
            bench_rows.append(
                {
                    "model": spec.name,
                    "applicable_to_uci": False,
                    "note": "Excluded: requires domain-named cibil_score/loan_term not present in anonymized UCI A1..A15.",
                    "cv_accuracy_mean": np.nan,
                    "cv_f1_macro_mean": np.nan,
                    "cv_roc_auc_mean": np.nan,
                    "holdout_accuracy": np.nan,
                    "holdout_precision_macro": np.nan,
                    "holdout_recall_macro": np.nan,
                    "holdout_f1_macro": np.nan,
                    "holdout_roc_auc": np.nan,
                }
            )
            continue

        # 5-fold CV benchmark with inner tuning? Use GridSearchCV on 5-fold CV for config + fold metrics
        pipe_cv = build_uci_pipeline_for_spec(spec)
        gs_cv = GridSearchCV(
            estimator=pipe_cv,
            param_grid=spec.param_grid,
            cv=cv_splits,
            scoring={"f1_macro": "f1_macro", "accuracy": "accuracy", "roc_auc": "roc_auc"},
            refit=PRIMARY_METRIC,
            n_jobs=-1,
        )
        gs_cv.fit(X_all, y_all)

        # Record per-fold metrics for the selected config
        fold_accs, fold_f1s, fold_aucs = [], [], []
        for fold_id, (tr_pos, val_pos) in enumerate(cv_splits):
            fp = build_uci_pipeline_for_spec(spec)
            fp.set_params(**gs_cv.best_params_)
            fp.fit(X_all.iloc[tr_pos], y_all.iloc[tr_pos])
            yp = fp.predict(X_all.iloc[val_pos])
            ys, _ = extract_positive_scores(fp, X_all.iloc[val_pos])
            yv = y_all.iloc[val_pos].values
            acc = float(accuracy_score(yv, yp))
            f1m = float(f1_score(yv, yp, average="macro", zero_division=0))
            try:
                auc = float(roc_auc_score(yv, ys))
            except ValueError:
                auc = 0.5
            fold_accs.append(acc)
            fold_f1s.append(f1m)
            fold_aucs.append(auc)
            fold_rows.append(
                {
                    "model": spec.name,
                    "fold": fold_id,
                    "accuracy": round(acc, 6),
                    "f1_macro": round(f1m, 6),
                    "roc_auc": round(auc, 6),
                }
            )

        # Independent 80/20 holdout evaluation (tune strictly inside 80% UCI train!)
        pipe_hold = build_uci_pipeline_for_spec(spec)
        gs_hold = GridSearchCV(
            estimator=pipe_hold,
            param_grid=spec.param_grid,
            cv=5,
            scoring=PRIMARY_METRIC,
            refit=True,
            n_jobs=-1,
        )
        gs_hold.fit(X_hold_tr, y_hold_tr)
        y_pred_te = gs_hold.best_estimator_.predict(X_hold_te)
        y_score_te, _ = extract_positive_scores(gs_hold.best_estimator_, X_hold_te)
        try:
            hold_auc = float(roc_auc_score(y_hold_te, y_score_te))
        except ValueError:
            hold_auc = 0.5

        hold_acc = float(accuracy_score(y_hold_te, y_pred_te))
        hold_prec = float(precision_score(y_hold_te, y_pred_te, average="macro", zero_division=0))
        hold_rec = float(recall_score(y_hold_te, y_pred_te, average="macro", zero_division=0))
        hold_f1 = float(f1_score(y_hold_te, y_pred_te, average="macro", zero_division=0))
        tn, fp_c, fn_c, tp_c = confusion_matrix(y_hold_te, y_pred_te, labels=[0, 1]).ravel()

        slug = _slug(spec.name)
        preds_table[f"pred_{slug}"] = y_pred_te.astype(int)
        probs_table[f"prob_{slug}"] = np.round(y_score_te.astype(float), 6)

        uci_configs[spec.name] = {
            "cv_best_params": gs_cv.best_params_,
            "holdout_train_best_params": gs_hold.best_params_,
            "uci_seed": seeds["uci_cv_seed"],
        }

        bench_rows.append(
            {
                "model": spec.name,
                "applicable_to_uci": True,
                "note": "Independent UCI Credit Approval experiment (690x16, anonymized A1..A15)",
                "cv_accuracy_mean": round(float(np.mean(fold_accs)), 6),
                "cv_accuracy_std": round(float(np.std(fold_accs, ddof=1)), 6),
                "cv_f1_macro_mean": round(float(np.mean(fold_f1s)), 6),
                "cv_f1_macro_std": round(float(np.std(fold_f1s, ddof=1)), 6),
                "cv_roc_auc_mean": round(float(np.mean(fold_aucs)), 6),
                "holdout_accuracy": round(hold_acc, 6),
                "holdout_precision_macro": round(hold_prec, 6),
                "holdout_recall_macro": round(hold_rec, 6),
                "holdout_f1_macro": round(hold_f1, 6),
                "holdout_roc_auc": round(hold_auc, 6),
                "holdout_tn": int(tn),
                "holdout_fp": int(fp_c),
                "holdout_fn": int(fn_c),
                "holdout_tp": int(tp_c),
            }
        )
        print(
            f"  [UCI] {spec.name:<24} 5-fold F1_macro={np.mean(fold_f1s):.4f} | Holdout F1_macro={hold_f1:.4f} | AUC={hold_auc:.4f}"
        )

    bench_df = pd.DataFrame(bench_rows)
    bench_df.to_csv(RAW_RESULTS_DIR / "uci_benchmark_results.csv", index=False)
    pd.DataFrame(fold_rows).to_csv(
        RAW_RESULTS_DIR / "uci_cv_fold_results.csv", index=False
    )
    preds_table.to_csv(RAW_RESULTS_DIR / "uci_test_predictions.csv", index=False)
    probs_table.to_csv(
        RAW_RESULTS_DIR / "uci_prediction_probabilities.csv", index=False
    )
    (RAW_RESULTS_DIR / "uci_model_configurations.json").write_text(
        json.dumps(uci_configs, indent=2), encoding="utf-8"
    )
    return bench_df


if __name__ == "__main__":
    run_uci_replication()
