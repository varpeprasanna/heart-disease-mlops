from dataclasses import dataclass
from typing import Any, cast

import pandas as pd

from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
)
from sklearn.pipeline import Pipeline

from src.config import RANDOM_STATE
from src.models.train import (
    build_logistic_regression_pipeline,
    build_random_forest_pipeline,
)


@dataclass
class TuningResult:
    """
    Container for hyperparameter tuning results.
    """

    model_name: str
    best_estimator: Pipeline
    best_params: dict[str, Any]
    best_cv_score: float
    search_results: pd.DataFrame


def build_cross_validator(
    n_splits: int = 5,
) -> StratifiedKFold:
    """
    Build the stratified cross-validator used during tuning.
    """

    return StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=RANDOM_STATE,
    )


def tune_logistic_regression(
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> TuningResult:
    """
    Tune Logistic Regression using GridSearchCV.

    ROC-AUC is used as the primary optimization metric.
    """

    model = build_logistic_regression_pipeline()

    parameter_grid = {
        "classifier__C": [
            0.01,
            0.1,
            1.0,
            10.0,
            100.0,
        ],
        "classifier__class_weight": [
            None,
            "balanced",
        ],
    }

    search = GridSearchCV(
        estimator=model,
        param_grid=parameter_grid,
        scoring="roc_auc",
        cv=build_cross_validator(),
        n_jobs=-1,
        refit=True,
        return_train_score=True,
    )

    search.fit(X_train, y_train)

    results_df = pd.DataFrame(
        search.cv_results_
    ).sort_values(
        "rank_test_score"
    )

    return TuningResult(
        model_name="logistic_regression_tuned",
        best_estimator=search.best_estimator_,
        best_params=search.best_params_,
        best_cv_score=float(search.best_score_),
        search_results=results_df,
    )


def tune_random_forest(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_iter: int = 30,
) -> TuningResult:
    """
    Tune Random Forest using RandomizedSearchCV.

    ROC-AUC is used as the primary optimization metric.
    """

    model = build_random_forest_pipeline()

    parameter_distributions = {
        "classifier__n_estimators": [
            100,
            200,
            300,
            500,
        ],
        "classifier__max_depth": [
            None,
            3,
            5,
            8,
            12,
        ],
        "classifier__min_samples_split": [
            2,
            5,
            10,
        ],
        "classifier__min_samples_leaf": [
            1,
            2,
            4,
        ],
        "classifier__max_features": [
            "sqrt",
            "log2",
            None,
        ],
        "classifier__class_weight": [
            None,
            "balanced",
        ],
    }

    search = RandomizedSearchCV(
        estimator=model,
        param_distributions=parameter_distributions,
        n_iter=n_iter,
        scoring="roc_auc",
        cv=build_cross_validator(),
        random_state=RANDOM_STATE,
        n_jobs=-1,
        refit=True,
        return_train_score=True,
    )

    search.fit(X_train, y_train)

    results_df = pd.DataFrame(
        search.cv_results_
    ).sort_values(
        "rank_test_score"
    )

    return TuningResult(
        model_name="random_forest_tuned",
        best_estimator=cast(Pipeline, search.best_estimator_),
        best_params=search.best_params_,
        best_cv_score=float(search.best_score_),
        search_results=results_df,
    )