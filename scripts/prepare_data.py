from src.data.clean import (
    clean_dataset,
    print_cleaning_report,
    save_processed_dataset,
    validate_cleaned_dataset,
)
from src.data.download import RAW_DATA_PATH
from src.data.validate import (
    load_raw_dataset,
    validate_dataset,
)


def main() -> None:
    """
    Load, validate, clean, verify, and save the dataset.
    """

    print(f"Loading raw dataset: {RAW_DATA_PATH}")

    raw_df = load_raw_dataset(RAW_DATA_PATH)

    validate_dataset(raw_df)

    print("Raw dataset validation: PASSED")

    cleaned_df = clean_dataset(raw_df)

    cleaning_summary = validate_cleaned_dataset(
        cleaned_df,
        expected_rows=len(raw_df),
    )

    output_path = save_processed_dataset(
        cleaned_df
    )

    print(f"Processed dataset saved to: {output_path}")

    print_cleaning_report(cleaning_summary)


if __name__ == "__main__":
    main()
