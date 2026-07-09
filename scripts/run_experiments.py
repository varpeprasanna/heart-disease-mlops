import pandas as pd

from src.config import (
    MLFLOW_EXPERIMENT_NAME,
    MLFLOW_TRACKING_URI,
    PROCESSED_DATA_PATH,
)
from src.data.preprocess import (
    create_train_test_split,
)
from src.models.evaluate import evaluate_model
from src.models.train import build_baseline_models
from src.models.tune import (
    tune_logistic_regression,
    tune_random_forest,
)
from src.tracking.mlflow_tracker import (
    configure_mlflow,
    log_experiment_run,
)


def build_metrics(result) -> dict[str, float]:
    """
    Convert an EvaluationResult into MLflow metrics.
    """

    return {
        "test_accuracy": result.accuracy,
        "test_precision": result.precision,
        "test_recall": result.recall,
        "test_f1": result.f1_score,
        "test_roc_auc": result.roc_auc,
        "cv_accuracy_mean": (
            result.cv_accuracy_mean
        ),
        "cv_accuracy_std": (
            result.cv_accuracy_std
        ),
        "cv_precision_mean": (
            result.cv_precision_mean
        ),
        "cv_recall_mean": (
            result.cv_recall_mean
        ),
        "cv_f1_mean": (
            result.cv_f1_mean
        ),
        "cv_roc_auc_mean": (
            result.cv_roc_auc_mean
        ),
    }


def log_model_experiment(
    run_name,
    model,
    parameters,
    data_split,
) -> None:
    """
    Evaluate and log one model experiment.
    """

    print(f"\nRunning experiment: {run_name}")

    result = evaluate_model(
        model_name=run_name,
        model=model,
        X_train=data_split.X_train,
        y_train=data_split.y_train,
        X_test=data_split.X_test,
        y_test=data_split.y_test,
    )

    run_id = log_experiment_run(
        run_name=run_name,
        model=model,
        parameters=parameters,
        metrics=build_metrics(result),
        X_test=data_split.X_test,
        y_test=data_split.y_test,
    )

    print(f"Run ID: {run_id}")
    print(
        f"Test ROC-AUC: {result.roc_auc:.4f}"
    )
    print(
        "CV ROC-AUC: "
        f"{result.cv_roc_auc_mean:.4f}"
    )


def main() -> None:
    """
    Run and track all baseline and tuned experiments.
    """

    configure_mlflow(
        tracking_uri=MLFLOW_TRACKING_URI,
        experiment_name=MLFLOW_EXPERIMENT_NAME,
    )

    print(
        f"MLflow tracking URI: "
        f"{MLFLOW_TRACKING_URI}"
    )

    print(
        "python -m mlflow ui "
        f"--backend-store-uri "
        f"\"{MLFLOW_TRACKING_URI}\""
    )

    df = pd.read_csv(PROCESSED_DATA_PATH)

    data_split = create_train_test_split(df)

    baseline_models = build_baseline_models()

    for run_name, model in baseline_models.items():

        parameters = (
            model
            .named_steps["classifier"]
            .get_params()
        )

        log_model_experiment(
            run_name=run_name,
            model=model,
            parameters=parameters,
            data_split=data_split,
        )

    print(
        "\nTuning Logistic Regression..."
    )

    logistic_tuning = (
        tune_logistic_regression(
            data_split.X_train,
            data_split.y_train,
        )
    )

    log_model_experiment(
        run_name="logistic_regression_tuned",
        model=logistic_tuning.best_estimator,
        parameters=logistic_tuning.best_params,
        data_split=data_split,
    )

    print("\nTuning Random Forest...")

    forest_tuning = tune_random_forest(
        data_split.X_train,
        data_split.y_train,
    )

    log_model_experiment(
        run_name="random_forest_tuned",
        model=forest_tuning.best_estimator,
        parameters=forest_tuning.best_params,
        data_split=data_split,
    )

    print("\n" + "=" * 60)
    print("ALL EXPERIMENTS LOGGED SUCCESSFULLY")
    print("=" * 60)

    print(
        "\nStart the MLflow UI with:"
    )

    print(
        "python -m mlflow ui "
        f"--backend-store-uri "
        f"\"{MLFLOW_TRACKING_URI}\""
    )


if __name__ == "__main__":
    main()
