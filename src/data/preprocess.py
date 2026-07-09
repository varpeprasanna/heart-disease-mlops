from dataclasses import dataclass

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler,
)

from src.config import (
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    NUMERICAL_FEATURES,
    RANDOM_STATE,
    TARGET_COLUMN,
    TEST_SIZE,
)


@dataclass
class DataSplit:
    """
    Container for train and test datasets.
    """

    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series


def validate_feature_columns(
    df: pd.DataFrame,
) -> None:
    """
    Verify that all required model features and the target
    column are present.

    Parameters
    ----------
    df : pd.DataFrame
        Processed Heart Disease dataset.

    Raises
    ------
    ValueError
        If required columns are missing.
    """

    required_columns = set(
        FEATURE_COLUMNS + [TARGET_COLUMN]
    )

    missing_columns = (
        required_columns - set(df.columns)
    )

    if missing_columns:
        raise ValueError(
            "Dataset is missing required columns: "
            f"{sorted(missing_columns)}"
        )


def split_features_target(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Separate model features from the target variable.

    Parameters
    ----------
    df : pd.DataFrame
        Processed dataset.

    Returns
    -------
    tuple[pd.DataFrame, pd.Series]
        Feature matrix X and target vector y.
    """

    validate_feature_columns(df)

    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].copy()

    return X, y


def create_train_test_split(
    df: pd.DataFrame,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> DataSplit:
    """
    Create a stratified train-test split.

    Stratification preserves the target class proportions
    in both training and test datasets.

    Parameters
    ----------
    df : pd.DataFrame
        Processed Heart Disease dataset.

    test_size : float
        Fraction of observations assigned to the test set.

    random_state : int
        Random seed for reproducibility.

    Returns
    -------
    DataSplit
        Container holding train and test data.
    """

    X, y = split_features_target(df)

    X_train, X_test, y_train, y_test = (
        train_test_split(
            X,
            y,
            test_size=test_size,
            random_state=random_state,
            stratify=y,
        )
    )

    return DataSplit(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
    )


def build_numerical_pipeline() -> Pipeline:
    """
    Build preprocessing steps for continuous features.

    Steps:
    1. Replace missing values with the training-set median.
    2. Standardize features to zero mean and unit variance.

    Returns
    -------
    Pipeline
        Numerical preprocessing pipeline.
    """

    return Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="median"),
            ),
            (
                "scaler",
                StandardScaler(),
            ),
        ]
    )


def build_categorical_pipeline() -> Pipeline:
    """
    Build preprocessing steps for categorical features.

    Steps:
    1. Replace missing values with the most frequent
       training-set category.
    2. One-hot encode categorical values.

    Unknown categories are ignored during inference so
    unseen values do not cause transformation failures.

    Returns
    -------
    Pipeline
        Categorical preprocessing pipeline.
    """

    return Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="most_frequent"
                ),
            ),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                ),
            ),
        ]
    )


def build_preprocessor() -> ColumnTransformer:
    """
    Build the complete feature preprocessing transformer.

    Returns
    -------
    ColumnTransformer
        Transformer containing numerical and categorical
        preprocessing pipelines.
    """

    numerical_pipeline = (
        build_numerical_pipeline()
    )

    categorical_pipeline = (
        build_categorical_pipeline()
    )

    return ColumnTransformer(
        transformers=[
            (
                "numerical",
                numerical_pipeline,
                NUMERICAL_FEATURES,
            ),
            (
                "categorical",
                categorical_pipeline,
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
