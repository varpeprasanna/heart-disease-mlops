from dataclasses import dataclass
from typing import Any

import pandas as pd
import numpy as np

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_validate,
)

from src.config import RANDOM_STATE


@dataclass
class EvaluationResult:
    """
    Container for model evaluation results.
    """

    model_name: str

    accuracy: float
    precision: float
    recall: float
    f1_score: float
    roc_auc: float

    cv_accuracy_mean: float
    cv_accuracy_std: float

    cv_precision_mean: float
    cv_recall_mean: float
    cv_f1_mean: float
    cv_roc_auc_mean: float

    confusion_matrix: list[list[int]]


def evaluate_model(
    model_name: str,
    model: Any,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> EvaluationResult:
    """
    Evaluate a classification model using
    stratified cross-validation and
    held-out test data.
    """

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
    }

    cv_results = cross_validate(
        estimator=model,
        X=X_train,
        y=y_train,
        cv=cv,
        scoring=scoring,
        n_jobs=-1,
    )

    # Train model
    model.fit(X_train, y_train)

    # Predictions
    predictions = model.predict(X_test)

    # Probability predictions
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(X_test)[:, 1]
    elif hasattr(model, "decision_function"):
        probabilities = model.decision_function(X_test)
    else:
        probabilities = predictions

    # Confusion Matrix
    cm = confusion_matrix(
        y_test,
        predictions,
    )

    return EvaluationResult(
        model_name=model_name,

        accuracy=float(
            accuracy_score(
                y_test,
                predictions,
            )
        ),

        precision=float(
            precision_score(
                y_test,
                predictions,
                zero_division=0,
            )
        ),

        recall=float(
            recall_score(
                y_test,
                predictions,
                zero_division=0,
            )
        ),

        f1_score=float(
            f1_score(
                y_test,
                predictions,
                zero_division=0,
            )
        ),

        roc_auc=float(
            roc_auc_score(
                y_test,
                probabilities,
            )
        ),

        cv_accuracy_mean=float(
            np.mean(cv_results["test_accuracy"])
        ),

        cv_accuracy_std=float(
            np.std(cv_results["test_accuracy"])
        ),

        cv_precision_mean=float(
            np.mean(cv_results["test_precision"])
        ),

        cv_recall_mean=float(
            np.mean(cv_results["test_recall"])
        ),

        cv_f1_mean=float(
            np.mean(cv_results["test_f1"])
        ),

        cv_roc_auc_mean=float(
            np.mean(cv_results["test_roc_auc"])
        ),

        confusion_matrix=cm.astype(int).tolist(),
    )