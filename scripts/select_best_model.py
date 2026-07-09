import json

import mlflow

from src.config import (
    MLFLOW_EXPERIMENT_NAME,
    MLFLOW_TRACKING_URI,
    MODEL_SELECTION_REPORT_PATH,
    PRODUCTION_MODEL_PATH,
    REGISTERED_MODEL_NAME,
)
from src.models.select import (
    add_registration_metadata,
    download_selected_model,
    load_experiment_runs,
    register_selected_model,
    select_best_run,
    selected_model_to_dict,
)


def main() -> None:
    """
    Select, export, and register the champion model.
    """

    mlflow.set_tracking_uri(
        MLFLOW_TRACKING_URI
    )

    print(
        f"MLflow tracking URI: "
        f"{MLFLOW_TRACKING_URI}"
    )

    print(
        f"Experiment: "
        f"{MLFLOW_EXPERIMENT_NAME}"
    )

    runs = load_experiment_runs(
        MLFLOW_EXPERIMENT_NAME
    )

    print(
        f"Completed runs found: {len(runs)}"
    )

    selected_model = select_best_run(runs)

    print("\n" + "=" * 60)
    print("SELECTED PRODUCTION MODEL")
    print("=" * 60)

    print(
        f"Run name:    "
        f"{selected_model.run_name}"
    )

    print(
        f"Run ID:      "
        f"{selected_model.run_id}"
    )

    print(
        f"Test recall: "
        f"{selected_model.test_recall:.4f}"
    )

    print(
        f"Test ROC-AUC:"
        f" {selected_model.test_roc_auc:.4f}"
    )

    print(
        f"Test F1:     "
        f"{selected_model.test_f1:.4f}"
    )

    print(
        f"CV ROC-AUC:  "
        f"{selected_model.cv_roc_auc_mean:.4f}"
    )

    model_path = download_selected_model(
        selected_model=selected_model,
        output_path=PRODUCTION_MODEL_PATH,
    )

    print(
        f"\nProduction artifact saved to: "
        f"{model_path}"
    )

    version = register_selected_model(
        selected_model=selected_model,
        registered_model_name=(
            REGISTERED_MODEL_NAME
        ),
    )

    add_registration_metadata(
        registered_model_name=(
            REGISTERED_MODEL_NAME
        ),
        version=version,
        selected_model=selected_model,
    )

    print(
        f"Registered model: "
        f"{REGISTERED_MODEL_NAME}"
    )

    print(
        f"Registered version: {version}"
    )

    report = selected_model_to_dict(
        selected_model
    )

    report["registered_model_name"] = (
        REGISTERED_MODEL_NAME
    )

    report["registered_version"] = version

    report["production_model_path"] = str(
        PRODUCTION_MODEL_PATH
    )

    MODEL_SELECTION_REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with MODEL_SELECTION_REPORT_PATH.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            report,
            file,
            indent=4,
        )

    print(
        f"Selection report saved to: "
        f"{MODEL_SELECTION_REPORT_PATH}"
    )

    print("\nSelection status: PASSED")


if __name__ == "__main__":
    main()
