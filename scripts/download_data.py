from src.data.download import download_dataset
from src.data.validate import (
    load_raw_dataset,
    print_validation_report,
    validate_dataset,
)


def main() -> None:
    """
    Download and validate the Heart Disease UCI dataset.
    """

    dataset_path = download_dataset()

    dataframe = load_raw_dataset(dataset_path)

    validation_summary = validate_dataset(dataframe)

    print_validation_report(validation_summary)


if __name__ == "__main__":
    main()
