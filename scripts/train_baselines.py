from pathlib import Path

import pandas as pd

from src.config import PROCESSED_DATA_PATH
from src.data.preprocess import create_train_test_split
from src.models.evaluate import evaluate_model
from src.models.train import build_baseline_models


def print_evaluation_result(result) -> None:
    """
    Print model evaluation results.
    """

    print("\n" + "=" * 60)
    print(result.model_name.upper().replace("_", " "))
    print("=" * 60)

    print("\nHeld-out test metrics:")

    print(f"Accuracy:  {result.accuracy:.4f}")
    print(f"Precision: {result.precision:.4f}")
    print(f"Recall:    {result.recall:.4f}")
    print(f"F1-score:  {result.f1_score:.4f}")
    print(f"ROC-AUC:   {result.roc_auc:.4f}")

    print("\n5-fold cross-validation metrics:")

    print(
        "Accuracy:  "
        f"{result.cv_accuracy_mean:.4f} "
        f"+/- {result.cv_accuracy_std:.4f}"
    )

    print(
        f"Precision: {result.cv_precision_mean:.4f}"
    )

    print(
        f"Recall:    {result.cv_recall_mean:.4f}"
    )

    print(
        f"F1-score:  {result.cv_f1_mean:.4f}"
    )

    print(
        f"ROC-AUC:   {result.cv_roc_auc_mean:.4f}"
    )

    print("\nConfusion matrix:")

    for row in result.confusion_matrix:
        print(f"  {row}")


def main() -> None:
    """
    Train and evaluate baseline classification models.
    """

    print(
        f"Loading dataset: {PROCESSED_DATA_PATH}"
    )

    df = pd.read_csv(PROCESSED_DATA_PATH)

    data_split = create_train_test_split(df)

    models = build_baseline_models()

    results = []

    for model_name, model in models.items():
        print(
            f"\nEvaluating model: {model_name}"
        )

        result = evaluate_model(
            model_name=model_name,
            model=model,
            X_train=data_split.X_train,
            y_train=data_split.y_train,
            X_test=data_split.X_test,
            y_test=data_split.y_test,
        )

        results.append(result)

        print_evaluation_result(result)

    print("\n" + "=" * 60)
    print("BASELINE MODEL COMPARISON")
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
            for result in results
        ]
    )

    print(
        comparison_df.to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )

    output_dir = Path("reports") / "ci"
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        output_dir / "baseline_model_metrics.csv"
    )

    comparison_df.to_csv(
        output_path,
        index=False,
    )

    print(
        f"\nTraining metrics saved to: "
        f"{output_path}"
    )

if __name__ == "__main__":
    main()
