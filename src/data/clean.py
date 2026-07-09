from pathlib import Path

import pandas as pd


PROCESSED_DATA_DIR = Path("data/processed")
PROCESSED_DATA_PATH = (
    PROCESSED_DATA_DIR / "heart_disease_processed.csv"
)

VALID_RAW_TARGETS = {0, 1, 2, 3, 4}
VALID_BINARY_TARGETS = {0, 1}


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean the raw Cleveland Heart Disease dataset.

    Cleaning steps:
    1. Create a defensive copy of the input DataFrame.
    2. Validate the original target values.
    3. Convert the original diagnosis target into a binary target:
       - 0 -> no heart disease
       - 1, 2, 3, 4 -> presence of heart disease
    4. Ensure all feature columns use numeric data types.

    Missing values are intentionally preserved. Imputation will be
    performed later inside the machine learning preprocessing pipeline
    to prevent data leakage.

    Parameters
    ----------
    df : pd.DataFrame
        Validated raw Heart Disease dataset.

    Returns
    -------
    pd.DataFrame
        Cleaned dataset with a binary target.

    Raises
    ------
    ValueError
        If unexpected target values or invalid feature values are found.
    """

    cleaned_df = df.copy()

    original_targets = set(
        cleaned_df["target"].dropna().unique()
    )

    unexpected_targets = (
        original_targets - VALID_RAW_TARGETS
    )

    if unexpected_targets:
        raise ValueError(
            "Unexpected raw target values found: "
            f"{sorted(unexpected_targets)}"
        )

    cleaned_df["target"] = (
        cleaned_df["target"] > 0
    ).astype(int)

    feature_columns = [
        column
        for column in cleaned_df.columns
        if column != "target"
    ]

    for column in feature_columns:
        cleaned_df[column] = pd.to_numeric(
            cleaned_df[column],
            errors="coerce",
        )

    return cleaned_df


def validate_cleaned_dataset(
    df: pd.DataFrame,
    expected_rows: int,
) -> dict:
    """
    Validate the cleaned Heart Disease dataset.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned dataset.

    expected_rows : int
        Number of rows expected after cleaning.

    Returns
    -------
    dict
        Summary of cleaned dataset quality.

    Raises
    ------
    ValueError
        If a critical cleaned-data check fails.
    """

    if df.empty:
        raise ValueError("Cleaned dataset is empty.")

    if len(df) != expected_rows:
        raise ValueError(
            "Row count changed during cleaning. "
            f"Expected {expected_rows}, found {len(df)}."
        )

    if df["target"].isna().any():
        raise ValueError(
            "Target column contains missing values."
        )

    target_values = set(df["target"].unique())

    if not target_values.issubset(
        VALID_BINARY_TARGETS
    ):
        raise ValueError(
            "Cleaned target is not binary. "
            f"Found values: {sorted(target_values)}"
        )

    if target_values != VALID_BINARY_TARGETS:
        raise ValueError(
            "Both binary target classes are required. "
            f"Found values: {sorted(target_values)}"
        )

    feature_columns = [
        column
        for column in df.columns
        if column != "target"
    ]

    non_numeric_columns = [
        column
        for column in feature_columns
        if not pd.api.types.is_numeric_dtype(df[column])
    ]

    if non_numeric_columns:
        raise ValueError(
            "Non-numeric feature columns found: "
            f"{non_numeric_columns}"
        )

    return {
        "rows": len(df),
        "columns": df.shape[1],
        "duplicate_rows": int(df.duplicated().sum()),
        "total_missing_values": int(
            df.isna().sum().sum()
        ),
        "target_distribution": {
            str(target): int(count)
            for target, count in (
                df["target"]
                .value_counts()
                .sort_index()
                .items()
            )
        },
    }


def save_processed_dataset(
    df: pd.DataFrame,
    output_path: Path = PROCESSED_DATA_PATH,
) -> Path:
    """
    Save the cleaned dataset as a CSV file.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned dataset.

    output_path : Path
        Destination path.

    Returns
    -------
    Path
        Path to the saved processed dataset.
    """

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    df.to_csv(
        output_path,
        index=False,
    )

    return output_path


def print_cleaning_report(summary: dict) -> None:
    """
    Print a readable cleaned-data verification report.
    """

    print("\n" + "=" * 60)
    print("PROCESSED DATASET VERIFICATION REPORT")
    print("=" * 60)

    print(
        f"Rows:                 {summary['rows']}"
    )
    print(
        f"Columns:              {summary['columns']}"
    )
    print(
        "Duplicate rows:       "
        f"{summary['duplicate_rows']}"
    )
    print(
        "Total missing values: "
        f"{summary['total_missing_values']}"
    )

    print("\nBinary target distribution:")

    for target, count in (
        summary["target_distribution"].items()
    ):
        label = (
            "No heart disease"
            if target == "0"
            else "Heart disease"
        )

        print(
            f"  - Class {target} "
            f"({label}): {count}"
        )

    print(
        "\nMissing values are intentionally preserved "
        "for pipeline-based imputation."
    )

    print("\nVerification status: PASSED")
    print("=" * 60)