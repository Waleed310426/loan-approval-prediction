"""Stage 6 (C15): Generate all 13 publication-grade figures (PNG 300 DPI, PDF, SVG, and CSV data)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import roc_curve
from sklearn.tree import plot_tree

from src.config import (
    CLEANED_DATA_DIR,
    FIGURES_DIR,
    NINE_MODEL_NAMES,
    RAW_DATA_DIR,
    RAW_KAGGLE_FEATURE_COLUMNS,
    RAW_RESULTS_DIR,
    SPLITS_DIR,
    ensure_directories,
)
from src.s04_model_training import build_pipeline_for_spec, get_nine_model_specs

sns.set_theme(style="whitegrid", context="paper", font_scale=1.05)


def _slug(name: str) -> str:
    return name.lower().replace(" ", "_").replace("+", "plus").replace("-", "_")


def _save_fig(fig: plt.Figure, stem: str, manifest: list[dict], source_csv: str, data_df: pd.DataFrame | None = None) -> None:
    png_path = FIGURES_DIR / f"{stem}.png"
    pdf_path = FIGURES_DIR / f"{stem}.pdf"
    svg_path = FIGURES_DIR / f"{stem}.svg"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(svg_path, bbox_inches="tight")
    plt.close(fig)

    data_csv_rel = ""
    if data_df is not None:
        dpath = FIGURES_DIR / f"{stem}_data.csv"
        data_df.to_csv(dpath, index=False)
        data_csv_rel = dpath.name

    manifest.append(
        {
            "figure_id": stem.split("_", 2)[:2][0] + "_" + stem.split("_", 2)[1],
            "stem": stem,
            "png_300dpi": png_path.name,
            "pdf_vector": pdf_path.name,
            "svg_vector": svg_path.name,
            "plot_data_csv": data_csv_rel,
            "source_raw_csv": source_csv,
        }
    )


def generate_all_figures() -> pd.DataFrame:
    """Create Fig. 1 through Fig. 13 from verified raw CSVs and leak-free pipelines."""
    ensure_directories()
    manifest: list[dict] = []

    kaggle_df = pd.read_csv(CLEANED_DATA_DIR / "kaggle_cleaned.csv")
    uci_df = pd.read_csv(CLEANED_DATA_DIR / "uci_cleaned.csv")
    train_meta = pd.read_csv(SPLITS_DIR / "train_indices.csv")
    train_df = kaggle_df.set_index("loan_id").loc[train_meta["loan_id"]].reset_index()

    # Fig. 1: Class Distribution (Kaggle & UCI)
    f1_rows = [
        {"dataset": "Kaggle (N=4269)", "class": "Approved", "count": int((kaggle_df["y"] == 1).sum())},
        {"dataset": "Kaggle (N=4269)", "class": "Rejected", "count": int((kaggle_df["y"] == 0).sum())},
        {"dataset": "UCI (N=690)", "class": "Approved (+)", "count": int((uci_df["y"] == 1).sum())},
        {"dataset": "UCI (N=690)", "class": "Rejected (-)", "count": int((uci_df["y"] == 0).sum())},
    ]
    f1_df = pd.DataFrame(f1_rows)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, ds_name, palette in [
        (axes[0], "Kaggle (N=4269)", ["#2ecc71", "#e74c3c"]),
        (axes[1], "UCI (N=690)", ["#3498db", "#e67e22"]),
    ]:
        sub = f1_df[f1_df["dataset"] == ds_name]
        bars = ax.bar(sub["class"], sub["count"], color=palette, edgecolor="black", width=0.55)
        tot = sub["count"].sum()
        for bar, cnt in zip(bars, sub["count"]):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                cnt + tot * 0.02,
                f"{cnt}\n({cnt / tot * 100:.1f}%)",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )
        ax.set_title(ds_name, fontweight="bold")
        ax.set_ylabel("Count")
        ax.set_ylim(0, tot * 0.78)
    fig.suptitle("Fig. 1: Class Distribution Across Kaggle and UCI Datasets", fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, "Fig_01_class_distribution", manifest, "eda_target_distribution.csv", f1_df)

    # Fig. 2: Credit Score Distribution (Training Split N=3415)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    sns.histplot(
        data=train_df,
        x="cibil_score",
        hue="loan_status",
        bins=24,
        palette={"Approved": "#2ecc71", "Rejected": "#e74c3c"},
        alpha=0.65,
        edgecolor="black",
        ax=axes[0],
    )
    axes[0].axvline(549.5, color="navy", linestyle="--", linewidth=1.6, label="Stump Threshold (549.5)")
    axes[0].set_title("CIBIL Score Histogram (Train Split N=3415)", fontweight="bold")
    axes[0].legend()
    sns.boxplot(
        data=train_df,
        x="loan_status",
        y="cibil_score",
        palette={"Approved": "#2ecc71", "Rejected": "#e74c3c"},
        ax=axes[1],
    )
    axes[1].axhline(549.5, color="navy", linestyle="--", linewidth=1.4)
    axes[1].set_title("CIBIL Score by Loan Status (Train Split)", fontweight="bold")
    fig.suptitle("Fig. 2: Credit Score (CIBIL) Distribution and Decision Threshold", fontweight="bold")
    fig.tight_layout()
    f2_df = train_df[["loan_id", "cibil_score", "loan_status", "y"]]
    _save_fig(fig, "Fig_02_credit_score_distribution", manifest, "eda_numeric_summary_train.csv", f2_df)

    # Fig. 3: KNN Hyperparameter Optimization
    search_df = pd.read_csv(RAW_RESULTS_DIR / "hyperparameter_search_results.csv")
    knn_df = search_df[search_df["model"] == "KNN"].copy()
    knn_params = knn_df["params_json"].apply(json.loads)
    knn_df["n_neighbors"] = knn_params.apply(lambda d: d["classifier__n_neighbors"])
    knn_df["weights"] = knn_params.apply(lambda d: d["classifier__weights"])
    knn_df["metric"] = knn_params.apply(lambda d: d["classifier__metric"])
    knn_df["config"] = knn_df["metric"] + " | " + knn_df["weights"]

    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    for cfg, grp in knn_df.groupby("config"):
        grp = grp.sort_values("n_neighbors")
        ax.plot(grp["n_neighbors"], grp["mean_cv_f1_macro"], marker="o", linewidth=2, label=cfg)
    best_knn = knn_df.loc[knn_df["is_selected"]].iloc[0]
    ax.scatter(
        [best_knn["n_neighbors"]],
        [best_knn["mean_cv_f1_macro"]],
        color="red",
        s=110,
        zorder=5,
        label=f"Selected (k={best_knn['n_neighbors']}, F1={best_knn['mean_cv_f1_macro']:.4f})",
    )
    ax.set_title("Fig. 3: KNN Hyperparameter Optimization (5-Fold CV Macro F1)", fontweight="bold")
    ax.set_xlabel("Number of Neighbors (k)")
    ax.set_ylabel("Mean 5-Fold CV Macro F1")
    ax.set_xticks(sorted(knn_df["n_neighbors"].unique()))
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    _save_fig(fig, "Fig_03_knn_hyperparameter_optimization", manifest, "hyperparameter_search_results.csv", knn_df)

    # Fig. 4: ROC Curves for All 9 Models (Held-Out Test Set N=854)
    probs_df = pd.read_csv(RAW_RESULTS_DIR / "prediction_probabilities.csv")
    bench_df = pd.read_csv(RAW_RESULTS_DIR / "benchmark_results.csv")
    y_test = probs_df["y_true"].values

    fig, ax = plt.subplots(figsize=(8.5, 6.2))
    roc_rows = []
    for m_name in NINE_MODEL_NAMES:
        col = f"prob_{_slug(m_name)}"
        fpr, tpr, _ = roc_curve(y_test, probs_df[col].values)
        auc_val = float(bench_df.loc[bench_df["model"] == m_name, "roc_auc"].iloc[0])
        ls = "--" if m_name == "Majority Baseline" else "-"
        ax.plot(fpr, tpr, linestyle=ls, linewidth=2, label=f"{m_name} (AUC={auc_val:.3f})")
        for f_v, t_v in zip(fpr, tpr):
            roc_rows.append({"model": m_name, "fpr": round(float(f_v), 6), "tpr": round(float(t_v), 6), "auc": auc_val})
    ax.set_title("Fig. 4: ROC Curves for All 9 Models (Held-Out Test Set, N=854)", fontweight="bold")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right", fontsize=8.2)
    fig.tight_layout()
    _save_fig(fig, "Fig_04_roc_curves", manifest, "prediction_probabilities.csv", pd.DataFrame(roc_rows))

    # Fig. 5: Confusion Matrices (All 9 Models in 3x3 Grid)
    cm_df = pd.read_csv(RAW_RESULTS_DIR / "confusion_matrices.csv")
    fig, axes = plt.subplots(3, 3, figsize=(11.5, 9.8))
    for ax, (_, row) in zip(axes.ravel(), cm_df.iterrows()):
        mat = np.array([[row["tn"], row["fp"]], [row["fn"], row["tp"]]])
        sns.heatmap(
            mat,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=["Rejected", "Approved"],
            yticklabels=["Rejected", "Approved"],
            ax=ax,
        )
        ax.set_title(row["model"], fontsize=9.5, fontweight="bold")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
    fig.suptitle("Fig. 5: Held-Out Test Confusion Matrices Across All 9 Models (N=854)", fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, "Fig_05_confusion_matrix", manifest, "confusion_matrices.csv", cm_df)

    # Fig. 6: Multi-model Permutation Importance
    perm_df = pd.read_csv(RAW_RESULTS_DIR / "permutation_importance.csv")
    piv_perm = perm_df.pivot(index="feature", columns="model", values="importance_mean")
    piv_perm["mean_across_models"] = piv_perm.mean(axis=1)
    piv_perm = piv_perm.sort_values("mean_across_models", ascending=True)
    plot_cols = [c for c in piv_perm.columns if c != "mean_across_models"]

    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    piv_perm[plot_cols].plot(kind="barh", ax=ax, width=0.78)
    ax.set_title("Fig. 6: Multi-Model Permutation Importance (30 Repeats, Macro F1 Drop)", fontweight="bold")
    ax.set_xlabel("Mean Decrease in Macro F1")
    ax.set_ylabel("Raw Feature")
    ax.legend(title="Model", fontsize=8, loc="lower right")
    fig.tight_layout()
    _save_fig(fig, "Fig_06_multi_model_permutation_importance", manifest, "permutation_importance.csv", perm_df)

    # Fig. 7: Feature Ablation Study
    ab_df = pd.read_csv(RAW_RESULTS_DIR / "ablation_results.csv")
    piv_ab = ab_df.pivot(index="feature_set", columns="model", values="test_f1_macro")
    order_ab = [
        "all_14_features",
        "raw_11_only_no_engineered",
        "without_asset_features",
        "cibil_and_term_only",
        "cibil_score_only",
        "without_cibil_score",
    ]
    piv_ab = piv_ab.reindex(order_ab)
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    sns.heatmap(piv_ab, annot=True, fmt=".4f", cmap="YlGnBu", linewidths=0.5, ax=ax)
    ax.set_title("Fig. 7: Feature Ablation Study — Held-Out Test Macro F1 Across Feature Sets", fontweight="bold")
    ax.set_xlabel("Model")
    ax.set_ylabel("Feature Set")
    fig.tight_layout()
    _save_fig(fig, "Fig_07_feature_ablation_study", manifest, "ablation_results.csv", ab_df)

    # Fig. 8: Experimental Framework Diagram
    fig, ax = plt.subplots(figsize=(12, 5.6))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 5.6)
    ax.axis("off")

    boxes = [
        (0.3, 3.2, 2.2, 1.5, "1. Raw Verified Data\n\nKaggle (4,269 x 13)\nUCI Official (690 x 16)\nSHA-256 + Dictionary", "#eaf2f8"),
        (3.0, 3.2, 2.3, 1.5, "2. Leak-Free Split\n\n80% Train (N=3,415)\n20% Test Held-Out (N=854)\nZero ID Overlap", "#e8f8f5"),
        (5.8, 3.2, 2.7, 1.5, "3. Inside-Fold Pipeline\n\nRow-wise Feat. Eng.\nMedian/OHE/Scaler\nSMOTE-NC (Train Folds Only)", "#fef9e7"),
        (9.0, 3.2, 2.7, 1.5, "4. Tuning & Nested CV\n\n9 Models (Macro F1)\n5-Fold CV GridSearch\n3x5 Outer / 3-Inner Nested CV", "#f5eef8"),
        (1.6, 0.7, 3.6, 1.5, "5. Held-Out Evaluation (N=854)\n\nConfusion Matrices + ROC-AUC\nMcNemar + Holm + Bootstrap CIs\nSubgroups + Cost + Tree Rules", "#fdedec"),
        (6.4, 0.7, 4.3, 1.5, "6. Robustness & External Check\n\nPermutation Importance + Ablation\nNegative Assets Sensitivity (28 rows)\nIndependent UCI Replication (N=690)", "#ebf5fb"),
    ]
    for x, y, w, h, text, fc in boxes:
        rect = patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.1,rounding_size=0.12",
            linewidth=1.4, edgecolor="#2c3e50", facecolor=fc
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8.8, fontweight="bold")

    arrows = [
        ((2.5, 3.95), (3.0, 3.95)),
        ((5.3, 3.95), (5.8, 3.95)),
        ((8.5, 3.95), (9.0, 3.95)),
        ((10.35, 3.2), (8.5, 2.2)),
        ((10.35, 3.2), (3.4, 2.2)),
    ]
    for p1, p2 in arrows:
        ax.annotate("", xy=p2, xytext=p1, arrowprops=dict(arrowstyle="->", lw=1.8, color="#2c3e50"))

    ax.set_title("Fig. 8: Zero-Leakage Reproducible Experimental Framework", fontsize=12, fontweight="bold", pad=10)
    fig.tight_layout()
    fw_df = pd.DataFrame([{"step": b[4].splitlines()[0], "details": b[4].replace("\n", " | ")} for b in boxes])
    _save_fig(fig, "Fig_08_experimental_framework", manifest, "splits/random_seeds.json", fw_df)

    # Fig. 9: Correlation Heatmap (Train Split)
    corr_df = pd.read_csv(RAW_RESULTS_DIR / "eda_correlation_matrix_train.csv", index_col=0)
    mask = np.triu(np.ones_like(corr_df, dtype=bool))
    fig, ax = plt.subplots(figsize=(10.5, 8.5))
    sns.heatmap(
        corr_df,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        vmin=-1,
        vmax=1,
        linewidths=0.4,
        annot_kws={"size": 8},
        ax=ax,
    )
    ax.set_title("Fig. 9: Feature Correlation Heatmap (Training Split N=3415)", fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, "Fig_09_correlation_heatmap", manifest, "eda_correlation_matrix_train.csv", corr_df.reset_index())

    # Fig. 10: Paired Statistical Comparisons & 95% Bootstrap CIs
    ci_df = pd.read_csv(RAW_RESULTS_DIR / "confidence_intervals.csv")
    stat_df = pd.read_csv(RAW_RESULTS_DIR / "statistical_tests.csv")
    f1_ci = ci_df[ci_df["metric"] == "f1_macro"].copy()
    f1_ci = f1_ci.sort_values("point_estimate", ascending=True)

    fig, ax = plt.subplots(figsize=(9.5, 5.0))
    y_pos = np.arange(len(f1_ci))
    errs = np.vstack(
        [
            f1_ci["point_estimate"].values - f1_ci["ci_lower_95"].values,
            f1_ci["ci_upper_95"].values - f1_ci["point_estimate"].values,
        ]
    )
    ax.errorbar(
        f1_ci["point_estimate"].values,
        y_pos,
        xerr=errs,
        fmt="o",
        color="#1f77b4",
        ecolor="#2c3e50",
        elinewidth=2,
        capsize=4,
    )
    for yp, (_, row) in zip(y_pos, f1_ci.iterrows()):
        ax.text(
            row["ci_upper_95"] + 0.008,
            yp,
            f"{row['point_estimate']:.4f} [{row['ci_lower_95']:.4f}, {row['ci_upper_95']:.4f}]",
            va="center",
            fontsize=8.2,
        )
    ax.set_yticks(y_pos)
    ax.set_yticklabels(f1_ci["model"].values)
    ax.set_xlim(0.32, 1.18)
    ax.set_title("Fig. 10: Held-Out Macro F1 with 95% Bootstrap Confidence Intervals (1,000 Resamples)", fontweight="bold")
    ax.set_xlabel("Macro F1 Score (95% CI)")
    fig.tight_layout()
    _save_fig(fig, "Fig_10_paired_statistical_comparisons", manifest, "confidence_intervals.csv", f1_ci)

    # Fig. 11: Nested Cross-Validation Distribution (15 Outer Splits)
    ncv_df = pd.read_csv(RAW_RESULTS_DIR / "nested_cv_results.csv")
    order_ncv = (
        ncv_df.groupby("model")["outer_f1_macro"].mean().sort_values(ascending=True).index.tolist()
    )
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    sns.boxplot(data=ncv_df, y="model", x="outer_f1_macro", order=order_ncv, color="#aed6f1", ax=ax)
    sns.stripplot(data=ncv_df, y="model", x="outer_f1_macro", order=order_ncv, color="#1b4f72", size=4, alpha=0.75, ax=ax)
    ax.set_title("Fig. 11: Repeated 5x3 Nested Cross-Validation Outer Macro F1 (N=3415 Train)", fontweight="bold")
    ax.set_xlabel("Outer Fold Macro F1")
    ax.set_ylabel("Model")
    fig.tight_layout()
    _save_fig(fig, "Fig_11_nested_cross_validation", manifest, "nested_cv_results.csv", ncv_df)

    # Fig. 12: Group-Level Evaluation (Education & Self-Employed)
    grp_df = pd.read_csv(RAW_RESULTS_DIR / "group_level_results.csv")
    sub_models = [
        "KNN",
        "Logistic Regression",
        "SVM",
        "Score-only Decision Stump",
        "Score + Term Tree",
        "Random Forest",
        "XGBoost",
        "Shallow Decision Tree",
    ]
    g_sub = grp_df[grp_df["model"].isin(sub_models)].copy()
    g_sub["subgroup"] = g_sub["group_column"] + "=" + g_sub["group_value"]
    fig, ax = plt.subplots(figsize=(11, 5.4))
    sns.barplot(data=g_sub, x="model", y="f1_macro", hue="subgroup", ax=ax)
    ax.set_ylim(0.82, 1.02)
    ax.set_title("Fig. 12: Subgroup Predictive Evaluation (Macro F1 on Held-Out Test Subgroups)", fontweight="bold")
    ax.set_ylabel("Macro F1")
    ax.set_xlabel("Model")
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    ax.legend(title="Subgroup", fontsize=8)
    fig.tight_layout()
    _save_fig(fig, "Fig_12_group_level_evaluation", manifest, "group_level_results.csv", g_sub)

    # Fig. 13: Shallow Decision Tree Rules Visualization (Original Units)
    model_configs = json.loads(
        (RAW_RESULTS_DIR / "model_configurations.json").read_text(encoding="utf-8")
    )
    dt_spec = [s for s in get_nine_model_specs() if s.name == "Shallow Decision Tree"][0]
    dt_pipe = build_pipeline_for_spec(dt_spec)
    dt_pipe.set_params(**model_configs["Shallow Decision Tree"]["best_pipeline_params"])
    dt_pipe.fit(train_df[RAW_KAGGLE_FEATURE_COLUMNS], train_df["y"].astype(int).values)
    feat_names = [f.split("__", 1)[-1] for f in dt_pipe.named_steps["preprocess"].get_feature_names_out()]

    fig, ax = plt.subplots(figsize=(15, 7.5))
    plot_tree(
        dt_pipe.named_steps["classifier"],
        feature_names=feat_names,
        class_names=["Rejected", "Approved"],
        filled=True,
        rounded=True,
        fontsize=9,
        ax=ax,
    )
    ax.set_title("Fig. 13: Shallow Decision Tree Rules (max_depth=4, 6 Leaves, Original Units)", fontweight="bold")
    fig.tight_layout()
    rules_txt = (RAW_RESULTS_DIR / "decision_tree_rules.txt").read_text(encoding="utf-8")
    f13_df = pd.DataFrame([{"line_no": i + 1, "rule_line": line} for i, line in enumerate(rules_txt.splitlines())])
    _save_fig(fig, "Fig_13_decision_tree_rules", manifest, "decision_tree_rules.txt", f13_df)

    man_df = pd.DataFrame(manifest)
    man_df.to_csv(FIGURES_DIR / "figure_data_manifest.csv", index=False)
    print(f"Stage 6 Figures complete: {len(man_df)} publication figures exported (PNG 300 DPI + PDF + SVG + CSV).")
    return man_df


if __name__ == "__main__":
    generate_all_figures()
