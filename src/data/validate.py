from pathlib import Path

import pandas as pd


EXPECTED_COLUMNS = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
    "target",
]

EXPECTED_COLUMN_COUNT = 14
EXPECTED_MIN_ROWS = 300


def load_raw_dataset(file_path: Path) -> pd.DataFrame:
    """
    Load the raw Cleveland Heart Disease dataset.

    The original UCI file does not contain a header row, so the expected
    feature names are assigned explicitly during loading.

    Parameters
    ----------
    file_path : Path
        Path to the raw dataset.

    Returns
    -------
    pd.DataFrame
        Raw dataset with assigned column names.

    Raises
    ------
    FileNotFoundError
        If the dataset file does not exist.
    """

    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {file_path}. "
            "Run the download script first."
        )

    return pd.read_csv(
        file_path,
        header=None,
        names=EXPECTED_COLUMNS,
        na_values="?",
    )


def validate_dataset(df: pd.DataFrame) -> dict:
    """
    Validate the basic structure and quality of the raw dataset.

    Parameters
    ----------
    df : pd.DataFrame
        Raw Heart Disease dataset.

    Returns
    -------
    dict
        Validation summary.

    Raises
    ------
    ValueError
        If a critical validation check fails.
    """

    if df.empty:
        raise ValueError("Dataset is empty.")

    if df.shape[1] != EXPECTED_COLUMN_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_COLUMN_COUNT} columns, "
            f"but found {df.shape[1]}."
        )

    missing_columns = set(EXPECTED_COLUMNS) - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing expected columns: {sorted(missing_columns)}"
        )

    if len(df) < EXPECTED_MIN_ROWS:
        raise ValueError(
            f"Expected at least {EXPECTED_MIN_ROWS} rows, "
            f"but found {len(df)}."
        )

    target_values = sorted(df["target"].dropna().unique().tolist())

    expected_target_values = {0, 1, 2, 3, 4}

    if not set(target_values).issubset(expected_target_values):
        raise ValueError(
            f"Unexpected target values found: {target_values}"
        )

    summary = {
        "rows": len(df),
        "columns": df.shape[1],
        "duplicate_rows": int(df.duplicated().sum()),
        "total_missing_values": int(df.isna().sum().sum()),
        "columns_with_missing_values": {
            column: int(count)
            for column, count in df.isna().sum().items()
            if count > 0
        },
        "target_values": target_values,
        "target_distribution": {
            str(key): int(value)
            for key, value in df["target"].value_counts().sort_index().items()
        },
    }

    return summary


def print_validation_report(summary: dict) -> None:
    """
    Print a readable dataset validation report.
    """

    print("\n" + "=" * 60)
    print("HEART DISEASE DATASET VALIDATION REPORT")
    print("=" * 60)

    print(f"Rows:                 {summary['rows']}")
    print(f"Columns:              {summary['columns']}")
    print(f"Duplicate rows:       {summary['duplicate_rows']}")
    print(
        f"Total missing values: {summary['total_missing_values']}"
    )

    print("\nColumns with missing values:")

    if summary["columns_with_missing_values"]:
        for column, count in summary[
            "columns_with_missing_values"
        ].items():
            print(f"  - {column}: {count}")
    else:
        print("  None")

    print(f"\nTarget values: {summary['target_values']}")

    print("\nTarget distribution:")

    for target, count in summary["target_distribution"].items():
        print(f"  - Class {target}: {count}")

    print("\nValidation status: PASSED")
    print("=" * 60)