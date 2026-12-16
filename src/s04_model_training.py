"""Stage 4 (C04): Exact definitions and zero-leakage pipeline builders for all 9 models."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.config import NINE_MODEL_NAMES, load_seeds
from src.s02_data_preprocessing import build_kaggle_model_pipeline, build_uci_model_pipeline


@dataclass(frozen=True)
class ModelSpec:
    """Specification of a model, its feature subset, scaling need, and hyperparameter grid."""

    name: str
    estimator: Any
    param_grid: dict[str, list[Any]]
    selected_columns: tuple[str, ...] | None = None
    scale_numeric: bool = True
    applicable_to_uci: bool = True


def get_nine_model_specs() -> list[ModelSpec]:
    """Return the exact 9 model specifications matching the scientific protocol."""
    seeds = load_seeds()
    m_seeds = seeds["models"]

    specs = [
        ModelSpec(
            name="Majority Baseline",
            estimator=DummyClassifier(strategy="most_frequent"),
            param_grid={"classifier__strategy": ["most_frequent"]},
            scale_numeric=False,
            applicable_to_uci=True,
        ),
        ModelSpec(
            name="KNN",
            estimator=KNeighborsClassifier(),
            param_grid={
                "classifier__n_neighbors": [1, 3, 5, 7, 9, 11, 15, 21],
                "classifier__weights": ["uniform", "distance"],
                "classifier__metric": ["euclidean", "manhattan"],
            },
            scale_numeric=True,
            applicable_to_uci=True,
        ),
        ModelSpec(
            name="Logistic Regression",
            estimator=LogisticRegression(
                max_iter=2000, random_state=m_seeds["Logistic Regression"]
            ),
            param_grid={
                "classifier__C": [0.01, 0.1, 1.0, 10.0],
                "classifier__solver": ["lbfgs", "liblinear"],
            },
            scale_numeric=True,
            applicable_to_uci=True,
        ),
        ModelSpec(
            name="SVM",
            estimator=SVC(probability=True, random_state=m_seeds["SVM"]),
            param_grid={
                "classifier__C": [0.1, 1.0, 10.0],
                "classifier__kernel": ["rbf", "linear"],
                "classifier__gamma": ["scale"],
            },
            scale_numeric=True,
            applicable_to_uci=True,
        ),
        ModelSpec(
            name="Random Forest",
            estimator=RandomForestClassifier(
                n_jobs=1, random_state=m_seeds["Random Forest"]
            ),
            param_grid={
                "classifier__n_estimators": [100, 200],
                "classifier__max_depth": [4, 6, 10],
                "classifier__min_samples_leaf": [1, 3],
            },
            scale_numeric=False,
            applicable_to_uci=True,
        ),
        ModelSpec(
            name="Score-only Decision Stump",
            estimator=DecisionTreeClassifier(
                max_depth=1, random_state=m_seeds["Score-only Decision Stump"]
            ),
            param_grid={
                "classifier__criterion": ["gini", "entropy"],
                "classifier__min_samples_leaf": [1, 5, 10],
            },
            selected_columns=("cibil_score",),
            scale_numeric=False,
            applicable_to_uci=False,
        ),
        ModelSpec(
            name="Score + Term Tree",
            estimator=DecisionTreeClassifier(
                random_state=m_seeds["Score + Term Tree"]
            ),
            param_grid={
                "classifier__max_depth": [2, 3, 4],
                "classifier__criterion": ["gini", "entropy"],
                "classifier__min_samples_leaf": [1, 5],
            },
            selected_columns=("cibil_score", "loan_term"),
            scale_numeric=False,
            applicable_to_uci=False,
        ),
        ModelSpec(
            name="Shallow Decision Tree",
            estimator=DecisionTreeClassifier(
                random_state=m_seeds["Shallow Decision Tree"]
            ),
            param_grid={
                "classifier__max_depth": [2, 3, 4, 5, 6],
                "classifier__criterion": ["gini", "entropy"],
                "classifier__min_samples_leaf": [1, 3, 5],
            },
            scale_numeric=False,
            applicable_to_uci=True,
        ),
        ModelSpec(
            name="XGBoost",
            estimator=XGBClassifier(
                eval_metric="logloss",
                n_jobs=1,
                random_state=m_seeds["XGBoost"],
            ),
            param_grid={
                "classifier__n_estimators": [100, 200],
                "classifier__max_depth": [3, 5],
                "classifier__learning_rate": [0.05, 0.1],
                "classifier__reg_lambda": [1.0, 5.0],
            },
            scale_numeric=False,
            applicable_to_uci=True,
        ),
    ]
    assert [s.name for s in specs] == NINE_MODEL_NAMES
    return specs


def build_pipeline_for_spec(
    spec: ModelSpec,
    use_smote_nc: bool = False,
    smote_seed: int = 42,
    include_engineered: bool = True,
    clip_negative_assets: bool = False,
    selected_columns_override: tuple[str, ...] | None = None,
):
    """Build a fresh leak-free Kaggle Pipeline for a ModelSpec."""
    cols = selected_columns_override if selected_columns_override is not None else spec.selected_columns
    # Disable SMOTE-NC when only numeric columns exist (e.g. Score-only / Score+Term)
    return build_kaggle_model_pipeline(
        estimator=spec.estimator,
        use_smote_nc=use_smote_nc,
        smote_seed=smote_seed,
        include_engineered=include_engineered,
        clip_negative_assets=clip_negative_assets,
        selected_columns=cols,
        scale_numeric=spec.scale_numeric,
    )


def build_uci_pipeline_for_spec(spec: ModelSpec):
    """Build a fresh leak-free UCI Pipeline for a general ModelSpec."""
    if not spec.applicable_to_uci:
        raise ValueError(f"{spec.name} is domain-specific and not applicable to anonymized UCI features.")
    return build_uci_model_pipeline(
        estimator=spec.estimator,
        scale_numeric=spec.scale_numeric,
    )


def extract_positive_scores(fitted_pipeline, X) -> tuple[Any, str]:
    """Return positive-class probability or decision score plus score type label."""
    if hasattr(fitted_pipeline, "predict_proba"):
        proba = fitted_pipeline.predict_proba(X)
        if proba.shape[1] == 2:
            return proba[:, 1], "predict_proba"
        # Single-class edge case
        return proba[:, 0], "predict_proba_single"
    if hasattr(fitted_pipeline, "decision_function"):
        return fitted_pipeline.decision_function(X), "decision_function"
    return fitted_pipeline.predict(X).astype(float), "binary_prediction"
