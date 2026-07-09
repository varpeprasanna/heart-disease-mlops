import pandas as pd
import pytest

from src.models.select import (
    select_best_run,
    validate_candidate_runs,
)


@pytest.fixture
def candidate_runs() -> pd.DataFrame:
    """
    Create controlled model-selection candidates.
    """

    return pd.DataFrame(
        [
            {
                "run_id": "run-logistic",
                "tags.mlflow.runName": (
                    "logistic_regression"
                ),
                "metrics.test_accuracy": 0.88,
                "metrics.test_precision": 0.84,
                "metrics.test_recall": 0.93,
                "metrics.test_f1": 0.88,
                "metrics.test_roc_auc": 0.97,
                "metrics.cv_roc_auc_mean": 0.90,
            },
            {
                "run_id": "run-forest",
                "tags.mlflow.runName": (
                    "random_forest"
                ),
                "metrics.test_accuracy": 0.85,
                "metrics.test_precision": 0.81,
                "metrics.test_recall": 0.89,
                "metrics.test_f1": 0.85,
                "metrics.test_roc_auc": 0.95,
                "metrics.cv_roc_auc_mean": 0.91,
            },
        ]
    )


def test_validate_candidate_runs(
    candidate_runs: pd.DataFrame,
) -> None:
    """
    Valid candidates should be retained.
    """

    validated = validate_candidate_runs(
        candidate_runs
    )

    assert len(validated) == 2


def test_model_selection_prioritizes_recall(
    candidate_runs: pd.DataFrame,
) -> None:
    """
    The model with stronger recall should win even when
    another model has slightly stronger CV ROC-AUC.
    """

    selected = select_best_run(
        candidate_runs
    )

    assert (
        selected.run_name
        == "logistic_regression"
    )

    assert selected.run_id == "run-logistic"


def test_roc_auc_breaks_recall_tie(
    candidate_runs: pd.DataFrame,
) -> None:
    """
    Test ROC-AUC should break a recall tie.
    """

    candidate_runs.loc[
        1,
        "metrics.test_recall",
    ] = 0.93

    selected = select_best_run(
        candidate_runs
    )

    assert (
        selected.run_name
        == "logistic_regression"
    )


def test_missing_required_metrics_raises_error(
    candidate_runs: pd.DataFrame,
) -> None:
    """
    Missing required metrics should fail validation.
    """

    invalid_runs = candidate_runs.drop(
        columns=["metrics.test_recall"]
    )

    with pytest.raises(
        ValueError,
        match="missing required columns",
    ):
        validate_candidate_runs(
            invalid_runs
        )
