import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import pandas as pd

from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    classification_report,
)
from sklearn.pipeline import Pipeline

from src.config import EXPERIMENT_ARTIFACTS_DIR


def configure_mlflow(
    tracking_uri: str,
    experiment_name: str,
) -> None:
    """
    Configure the MLflow tracking location and experiment.
    """

    mlflow.set_tracking_uri(tracking_uri)

    mlflow.set_experiment(experiment_name)


def create_run_artifact_directory(
    run_name: str,
) -> Path:
    """
    Create a local temporary artifact directory for one run.
    """

    artifact_dir = (
        EXPERIMENT_ARTIFACTS_DIR / run_name
    )

    artifact_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    return artifact_dir


def save_confusion_matrix_plot(
    y_true: pd.Series,
    predictions: Any,
    output_path: Path,
) -> None:
    """
    Create and save a confusion matrix plot.
    """

    display = (
        ConfusionMatrixDisplay.from_predictions(
            y_true,
            predictions,
            display_labels=[
                "No Heart Disease",
                "Heart Disease",
            ],
        )
    )

    display.ax_.set_title(
        "Confusion Matrix"
    )

    display.figure_.tight_layout()

    display.figure_.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(display.figure_)


def save_roc_curve_plot(
    y_true: pd.Series,
    probabilities: Any,
    output_path: Path,
) -> None:
    """
    Create and save a ROC curve.
    """

    display = RocCurveDisplay.from_predictions(
        y_true,
        probabilities,
        name="Classifier",
    )

    display.ax_.set_title(
        "Receiver Operating Characteristic Curve"
    )

    display.figure_.tight_layout()

    display.figure_.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(display.figure_)


def save_classification_report(
    y_true: pd.Series,
    predictions: Any,
    output_path: Path,
) -> None:
    """
    Save the classification report as JSON.
    """

    report = classification_report(
        y_true,
        predictions,
        output_dict=True,
        zero_division=0,
    )

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            report,
            file,
            indent=4,
        )


def log_experiment_run(
    run_name: str,
    model: Pipeline,
    parameters: dict[str, Any],
    metrics: dict[str, float],
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> str:
    """
    Log one complete model experiment to MLflow.

    Logs:
    - parameters;
    - evaluation metrics;
    - confusion matrix;
    - ROC curve;
    - classification report;
    - complete preprocessing and model pipeline.
    """

    artifact_dir = (
        create_run_artifact_directory(run_name)
    )

    predictions = model.predict(X_test)

    probabilities = model.predict_proba(
        X_test
    )[:, 1]

    confusion_matrix_path = (
        artifact_dir / "confusion_matrix.png"
    )

    roc_curve_path = (
        artifact_dir / "roc_curve.png"
    )

    classification_report_path = (
        artifact_dir
        / "classification_report.json"
    )

    save_confusion_matrix_plot(
        y_true=y_test,
        predictions=predictions,
        output_path=confusion_matrix_path,
    )

    save_roc_curve_plot(
        y_true=y_test,
        probabilities=probabilities,
        output_path=roc_curve_path,
    )

    save_classification_report(
        y_true=y_test,
        predictions=predictions,
        output_path=classification_report_path,
    )

    with mlflow.start_run(
        run_name=run_name
    ) as active_run:

        mlflow.log_params(parameters)

        mlflow.log_metrics(metrics)

        mlflow.log_artifact(
            str(confusion_matrix_path),
            artifact_path="plots",
        )

        mlflow.log_artifact(
            str(roc_curve_path),
            artifact_path="plots",
        )

        mlflow.log_artifact(
            str(classification_report_path),
            artifact_path="reports",
        )

        mlflow.sklearn.log_model(
            sk_model=model,
            name="model",
            skops_trusted_types=[
                "numpy.dtype",
                "sklearn.compose._column_transformer._RemainderColsList",
            ],
        )
        return active_run.info.run_id