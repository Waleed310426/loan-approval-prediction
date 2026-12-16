"""Stage 4 (C07): Fit tuned 9 models on full train set and evaluate once on held-out test set."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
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
)
from src.s04_model_training import (
    build_pipeline_for_spec,
    extract_positive_scores,
    get_nine_model_specs,
)


def _slug(name: str) -> str:
    return (
        name.lower()
        .replace(" ", "_")
        .replace("+", "plus")
        .replace("-", "_")
    )


def run_final_test_evaluation() -> pd.DataFrame:
    """Train each tuned pipeline on 3,415 train rows and evaluate once on 854 test rows."""
    ensure_directories()
    configs_path = RAW_RESULTS_DIR / "model_configurations.json"
    if not configs_path.exists():
        raise FileNotFoundError(
            "model_configurations.json not found. Run Stage 4 tuning (s05_hyperparameter_tuning) first."
        )
    model_configs = json.loads(configs_path.read_text(encoding="utf-8"))

    kaggle_df = pd.read_csv(CLEANED_DATA_DIR / "kaggle_cleaned.csv")
    train_meta = pd.read_csv(SPLITS_DIR / "train_indices.csv")
    test_meta = pd.read_csv(SPLITS_DIR / "test_indices.csv")

    train_df = kaggle_df.set_index("loan_id").loc[train_meta["loan_id"]].reset_index()
    test_df = kaggle_df.set_index("loan_id").loc[test_meta["loan_id"]].reset_index()
    assert set(train_df["loan_id"]).isdisjoint(set(test_df["loan_id"]))

    X_train = train_df[RAW_KAGGLE_FEATURE_COLUMNS].copy()
    y_train = train_df["y"].astype(int).values
    X_test = test_df[RAW_KAGGLE_FEATURE_COLUMNS].copy()
    y_test = test_df["y"].astype(int).values

    preds_table = pd.DataFrame(
        {
            "loan_id": test_df["loan_id"].values,
            "y_true": y_test,
            "loan_status_true": test_df["loan_status"].values,
        }
    )
    probs_table = pd.DataFrame(
        {
            "loan_id": test_df["loan_id"].values,
            "y_true": y_test,
            "positive_class_label": "Approved",
        }
    )

    benchmark_rows = []
    cm_rows = []
    cls_report_rows = []

    specs = get_nine_model_specs()
    for spec in specs:
        pipe = build_pipeline_for_spec(spec)
        best_params = model_configs[spec.name]["best_pipeline_params"]
        pipe.set_params(**best_params)
        pipe.fit(X_train, y_train)

        y_pred = pipe.predict(X_test)
        y_score, score_type = extract_positive_scores(pipe, X_test)

        acc = float(accuracy_score(y_test, y_pred))
        prec_macro = float(precision_score(y_test, y_pred, average="macro", zero_division=0))
        rec_macro = float(recall_score(y_test, y_pred, average="macro", zero_division=0))
        f1_macro = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
        prec_pos = float(precision_score(y_test, y_pred, pos_label=1, zero_division=0))
        rec_pos = float(recall_score(y_test, y_pred, pos_label=1, zero_division=0))
        f1_pos = float(f1_score(y_test, y_pred, pos_label=1, zero_division=0))
        try:
            roc_auc = float(roc_auc_score(y_test, y_score))
        except ValueError:
            roc_auc = 0.5

        benchmark_rows.append(
            {
                "model": spec.name,
                "n_test": int(len(y_test)),
                "accuracy": round(acc, 6),
                "precision_macro": round(prec_macro, 6),
                "recall_macro": round(rec_macro, 6),
                "f1_macro": round(f1_macro, 6),
                "roc_auc": round(roc_auc, 6),
                "precision_approved_pos": round(prec_pos, 6),
                "recall_approved_pos": round(rec_pos, 6),
                "f1_approved_pos": round(f1_pos, 6),
                "score_type": score_type,
            }
        )

        col_slug = _slug(spec.name)
        preds_table[f"pred_{col_slug}"] = y_pred.astype(int)
        probs_table[f"prob_{col_slug}"] = np.round(y_score.astype(float), 6)

        tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()
        cm_rows.append(
            {
                "model": spec.name,
                "tn": int(tn),
                "fp": int(fp),
                "fn": int(fn),
                "tp": int(tp),
                "total": int(tn + fp + fn + tp),
            }
        )

        rep_dict = classification_report(
            y_test,
            y_pred,
            labels=[0, 1],
            target_names=["Rejected", "Approved"],
            output_dict=True,
            zero_division=0,
        )
        for cls_key in ["Rejected", "Approved", "macro avg", "weighted avg"]:
            entry = rep_dict[cls_key]
            cls_report_rows.append(
                {
                    "model": spec.name,
                    "class_or_avg": cls_key,
                    "precision": round(float(entry["precision"]), 6),
                    "recall": round(float(entry["recall"]), 6),
                    "f1_score": round(float(entry["f1-score"]), 6),
                    "support": int(entry["support"]),
                }
            )

        print(
            f"  [Test Eval] {spec.name:<26} Acc={acc:.4f} | F1_macro={f1_macro:.4f} | AUC={roc_auc:.4f} | CM=[{tn},{fp};{fn},{tp}]"
        )

    bench_df = pd.DataFrame(benchmark_rows)
    bench_df.to_csv(RAW_RESULTS_DIR / "benchmark_results.csv", index=False)
    preds_table.to_csv(RAW_RESULTS_DIR / "test_predictions.csv", index=False)
    probs_table.to_csv(RAW_RESULTS_DIR / "prediction_probabilities.csv", index=False)
    pd.DataFrame(cm_rows).to_csv(RAW_RESULTS_DIR / "confusion_matrices.csv", index=False)
    pd.DataFrame(cls_report_rows).to_csv(
        RAW_RESULTS_DIR / "classification_reports.csv", index=False
    )
    return bench_df


if __name__ == "__main__":
    run_final_test_evaluation()
