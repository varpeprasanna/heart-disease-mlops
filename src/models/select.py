from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import joblib
import mlflow
import pandas as pd
from mlflow import MlflowClient


@dataclass
class SelectedModel:
    """
    Metadata describing the selected production model.
    """

    run_id: str
    run_name: str
    test_accuracy: float
    test_precision: float
    test_recall: float
    test_f1: float
    test_roc_auc: float
    cv_roc_auc_mean: float


REQUIRED_METRICS = [
    "test_accuracy",
    "test_precision",
    "test_recall",
    "test_f1",
    "test_roc_auc",
    "cv_roc_auc_mean",
]


def load_experiment_runs(
    experiment_name: str,
) -> pd.DataFrame:
    """
    Load finished MLflow runs for an experiment.
    """

    experiment = mlflow.get_experiment_by_name(
        experiment_name
    )

    if experiment is None:
        raise ValueError(
            f"MLflow experiment not found: "
            f"{experiment_name}"
        )

    runs = mlflow.search_runs(
        experiment_ids=[
            experiment.experiment_id
        ],
        filter_string=(
            "attributes.status = 'FINISHED'"
        ),
    )

    if runs.empty:
        raise ValueError(
            "No completed MLflow runs were found."
        )

    return runs


def validate_candidate_runs(
    runs: pd.DataFrame,
) -> pd.DataFrame:
    """
    Keep only runs containing every metric required
    for model selection.
    """

    metric_columns = [
        f"metrics.{metric}"
        for metric in REQUIRED_METRICS
    ]

    required_columns = [
        "run_id",
        "tags.mlflow.runName",
        *metric_columns,
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in runs.columns
    ]

    if missing_columns:
        raise ValueError(
            "MLflow runs are missing required columns: "
            f"{missing_columns}"
        )

    candidates = (
        runs[required_columns]
        .dropna()
        .copy()
    )

    if candidates.empty:
        raise ValueError(
            "No runs contain all required "
            "selection metrics."
        )

    return candidates


def select_best_run(
    runs: pd.DataFrame,
) -> SelectedModel:
    """
    Select the production champion.

    Selection order:
    1. Highest held-out recall.
    2. Highest held-out ROC-AUC.
    3. Highest held-out F1 score.
    4. Highest cross-validation ROC-AUC.

    This ordering prioritizes reducing false negatives
    while still considering discrimination and
    generalization performance.
    """

    candidates = validate_candidate_runs(runs)

    ranked = candidates.sort_values(
        by=[
            "metrics.test_recall",
            "metrics.test_roc_auc",
            "metrics.test_f1",
            "metrics.cv_roc_auc_mean",
        ],
        ascending=False,
    )

    winner = ranked.iloc[0]

    return SelectedModel(
        run_id=str(winner["run_id"]),
        run_name=str(
            winner["tags.mlflow.runName"]
        ),
        test_accuracy=float(
            winner["metrics.test_accuracy"]
        ),
        test_precision=float(
            winner["metrics.test_precision"]
        ),
        test_recall=float(
            winner["metrics.test_recall"]
        ),
        test_f1=float(
            winner["metrics.test_f1"]
        ),
        test_roc_auc=float(
            winner["metrics.test_roc_auc"]
        ),
        cv_roc_auc_mean=float(
            winner["metrics.cv_roc_auc_mean"]
        ),
    )


def download_selected_model(
    selected_model: SelectedModel,
    output_path: Path,
) -> Path:
    """
    Download the complete pipeline from the selected
    MLflow run and export it as a joblib artifact.
    """

    model_uri = (
        f"runs:/{selected_model.run_id}/model"
    )

    model = mlflow.sklearn.load_model(
        model_uri
    )

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    joblib.dump(
        model,
        output_path,
    )

    return output_path


def register_selected_model(
    selected_model: SelectedModel,
    registered_model_name: str,
) -> int:
    """
    Register the selected MLflow model.

    Returns
    -------
    int
        Registered model version number.
    """

    model_uri = (
        f"runs:/{selected_model.run_id}/model"
    )

    registered = mlflow.register_model(
        model_uri=model_uri,
        name=registered_model_name,
    )

    return int(registered.version)


def add_registration_metadata(
    registered_model_name: str,
    version: int,
    selected_model: SelectedModel,
) -> None:
    """
    Attach useful metadata to the registered model version.
    """

    client = MlflowClient()

    metadata: dict[str, Any] = {
        "source_run_id": selected_model.run_id,
        "source_run_name": selected_model.run_name,
        "selection_reason": (
            "Selected by recall, then ROC-AUC, "
            "F1, and CV ROC-AUC."
        ),
        "test_recall": selected_model.test_recall,
        "test_roc_auc": selected_model.test_roc_auc,
        "cv_roc_auc_mean": (
            selected_model.cv_roc_auc_mean
        ),
    }

    for key, value in metadata.items():
        client.set_model_version_tag(
            name=registered_model_name,
            version=str(version),
            key=key,
            value=str(value),
        )


def selected_model_to_dict(
    selected_model: SelectedModel,
) -> dict[str, Any]:
    """
    Convert selected model metadata to a dictionary.
    """

    return asdict(selected_model)
