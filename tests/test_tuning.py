import pandas as pd
import pytest

from src.config import PROCESSED_DATA_PATH
from src.data.preprocess import create_train_test_split
from src.models.tune import (
    tune_logistic_regression,
    tune_random_forest,
)


@pytest.fixture
def training_data():
    """
    Return the training partition used by tuning tests.
    """

    df = pd.read_csv(PROCESSED_DATA_PATH)

    data_split = create_train_test_split(df)

    return (
        data_split.X_train,
        data_split.y_train,
    )


def test_logistic_regression_tuning(
    training_data,
) -> None:
    """
    Logistic Regression tuning should return a fitted
    best estimator and valid ROC-AUC score.
    """

    X_train, y_train = training_data

    result = tune_logistic_regression(
        X_train,
        y_train,
    )

    assert result.best_estimator is not None

    assert (
        0.0 <= result.best_cv_score <= 1.0
    )

    assert "classifier__C" in (
        result.best_params
    )


def test_random_forest_tuning(
    training_data,
) -> None:
    """
    Random Forest tuning should return a fitted best
    estimator and valid ROC-AUC score.
    """

    X_train, y_train = training_data

    result = tune_random_forest(
        X_train,
        y_train,
        n_iter=2,
    )

    assert result.best_estimator is not None

    assert (
        0.0 <= result.best_cv_score <= 1.0
    )

    assert "classifier__n_estimators" in (
        result.best_params
    )
