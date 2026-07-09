import pandas as pd
import pytest

from src.config import PROCESSED_DATA_PATH
from src.data.preprocess import create_train_test_split
from src.models.train import build_baseline_models


@pytest.fixture
def data_split():
    """
    Create the train-test split used by model tests.
    """

    df = pd.read_csv(PROCESSED_DATA_PATH)

    return create_train_test_split(df)


@pytest.mark.parametrize(
    "model_name",
    [
        "logistic_regression",
        "random_forest",
    ],
)
def test_baseline_model_trains_and_predicts(
    data_split,
    model_name: str,
) -> None:
    """
    Every baseline model should train and return one
    prediction for every test observation.
    """

    models = build_baseline_models()

    model = models[model_name]

    model.fit(
        data_split.X_train,
        data_split.y_train,
    )

    predictions = model.predict(
        data_split.X_test
    )

    assert len(predictions) == len(
        data_split.X_test
    )

    assert set(predictions).issubset({0, 1})


@pytest.mark.parametrize(
    "model_name",
    [
        "logistic_regression",
        "random_forest",
    ],
)
def test_baseline_model_returns_valid_probabilities(
    data_split,
    model_name: str,
) -> None:
    """
    Every model should return valid class probabilities.
    """

    models = build_baseline_models()

    model = models[model_name]

    model.fit(
        data_split.X_train,
        data_split.y_train,
    )

    probabilities = model.predict_proba(
        data_split.X_test
    )

    assert probabilities.shape == (
        len(data_split.X_test),
        2,
    )

    assert (
        (probabilities >= 0)
        & (probabilities <= 1)
    ).all()


def test_all_baseline_models_are_available() -> None:
    """
    The model registry should contain both required
    baseline classifiers.
    """

    models = build_baseline_models()

    assert set(models.keys()) == {
        "logistic_regression",
        "random_forest",
    }
