import pandas as pd

from src.config import PROCESSED_DATA_PATH
from src.data.preprocess import create_train_test_split
from src.models.evaluate import (
    EvaluationResult,
    evaluate_model,
)
from src.models.tune import (
    TuningResult,
    tune_logistic_regression,
    tune_random_forest,
)


def print_tuning_result(
    tuning_result: TuningResult,
) -> None:
    """
    Print the best tuning configuration.
    """

    print("\n" + "=" * 60)
    print(
        f"TUNING RESULT: "
        f"{tuning_result.model_name.upper()}"
    )
    print("=" * 60)

    print(
        f"Best CV ROC-AUC: "
        f"{tuning_result.best_cv_score:.4f}"
    )

    print("\nBest parameters:")

    for parameter, value in (
        tuning_result.best_params.items()
    ):
        print(f"  - {parameter}: {value}")


def print_evaluation_result(
    result: EvaluationResult,
) -> None:
    """
    Print held-out and cross-validation metrics.
    """

    print("\nHeld-out test metrics:")

    print(f"Accuracy:  {result.accuracy:.4f}")
    print(f"Precision: {result.precision:.4f}")
    print(f"Recall:    {result.recall:.4f}")
    print(f"F1-score:  {result.f1_score:.4f}")
    print(f"ROC-AUC:   {result.roc_auc:.4f}")

    print("\n5-fold cross-validation metrics:")

    print(
        f"Accuracy:  "
        f"{result.cv_accuracy_mean:.4f} "
        f"+/- {result.cv_accuracy_std:.4f}"
    )

    print(
        f"Precision: "
        f"{result.cv_precision_mean:.4f}"
    )

    print(
        f"Recall:    "
        f"{result.cv_recall_mean:.4f}"
    )

    print(
        f"F1-score:  "
        f"{result.cv_f1_mean:.4f}"
    )

    print(
        f"ROC-AUC:   "
        f"{result.cv_roc_auc_mean:.4f}"
    )

    print("\nConfusion matrix:")

    for row in result.confusion_matrix:
        print(f"  {row}")


def main() -> None:
    """
    Tune and evaluate both classification models.
    """

    print(
        f"Loading dataset: {PROCESSED_DATA_PATH}"
    )

    df = pd.read_csv(PROCESSED_DATA_PATH)

    data_split = create_train_test_split(df)

    tuning_results = [
        tune_logistic_regression(
            data_split.X_train,
            data_split.y_train,
        ),
        tune_random_forest(
            data_split.X_train,
            data_split.y_train,
        ),
    ]

    evaluation_results = []

    for tuning_result in tuning_results:
        print_tuning_result(tuning_result)

        evaluation_result = evaluate_model(
            model_name=tuning_result.model_name,
            model=tuning_result.best_estimator,
            X_train=data_split.X_train,
            y_train=data_split.y_train,
            X_test=data_split.X_test,
            y_test=data_split.y_test,
        )

        evaluation_results.append(
            evaluation_result
        )

        print_evaluation_result(
            evaluation_result
        )

    print("\n" + "=" * 60)
    print("TUNED MODEL COMPARISON")
    print("=" * 60)

    comparison_df = pd.DataFrame(
        [
            {
                "model": result.model_name,
                "accuracy": result.accuracy,
                "precision": result.precision,
                "recall": result.recall,
                "f1_score": result.f1_score,
                "roc_auc": result.roc_auc,
                "cv_roc_auc": (
                    result.cv_roc_auc_mean
                ),
            }
            for result in evaluation_results
        ]
    )

    print(
        comparison_df.to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )


if __name__ == "__main__":
    main()
