import pandas as pd
import pytest
from sklearn.utils.validation import assert_all_finite

from src.config import (
    FEATURE_COLUMNS,
    PROCESSED_DATA_PATH,
)
from src.data.preprocess import (
    build_preprocessor,
    create_train_test_split,
    split_features_target,
)


@pytest.fixture
def processed_dataframe() -> pd.DataFrame:
    """
    Load the processed dataset for preprocessing tests.
    """

    return pd.read_csv(PROCESSED_DATA_PATH)


def test_split_features_target(
    processed_dataframe: pd.DataFrame,
) -> None:
    """
    Feature and target separation should preserve
    the expected number of observations.
    """

    X, y = split_features_target(
        processed_dataframe
    )

    assert len(X) == len(processed_dataframe)
    assert len(y) == len(processed_dataframe)

    assert list(X.columns) == FEATURE_COLUMNS

    assert "target" not in X.columns


def test_train_test_split_preserves_all_rows(
    processed_dataframe: pd.DataFrame,
) -> None:
    """
    Train and test sets together should contain every
    original observation.
    """

    data_split = create_train_test_split(
        processed_dataframe
    )

    total_rows = (
        len(data_split.X_train)
        + len(data_split.X_test)
    )

    assert total_rows == len(
        processed_dataframe
    )


def test_train_test_split_is_stratified(
    processed_dataframe: pd.DataFrame,
) -> None:
    """
    Target proportions should remain approximately equal
    after stratified splitting.
    """

    data_split = create_train_test_split(
        processed_dataframe
    )

    original_ratio = (
        processed_dataframe["target"].mean()
    )

    train_ratio = data_split.y_train.mean()
    test_ratio = data_split.y_test.mean()

    assert train_ratio == pytest.approx(
        original_ratio,
        abs=0.02,
    )

    assert test_ratio == pytest.approx(
        original_ratio,
        abs=0.02,
    )


def test_preprocessor_removes_missing_values(
    processed_dataframe: pd.DataFrame,
) -> None:
    """
    The fitted preprocessing pipeline should produce
    output without missing or infinite values.
    """

    data_split = create_train_test_split(
        processed_dataframe
    )

    preprocessor = build_preprocessor()

    transformed_train = preprocessor.fit_transform(
        data_split.X_train
    )

    assert_all_finite(transformed_train)


def test_train_and_test_feature_dimensions_match(
    processed_dataframe: pd.DataFrame,
) -> None:
    """
    Training and test transformations must produce
    the same number of features.
    """

    data_split = create_train_test_split(
        processed_dataframe
    )

    preprocessor = build_preprocessor()

    transformed_train = preprocessor.fit_transform(
        data_split.X_train
    )

    transformed_test = preprocessor.transform(
        data_split.X_test
    )

    assert (
        transformed_train.shape[1]
        == transformed_test.shape[1]
    )


def test_preprocessor_handles_unknown_category(
    processed_dataframe: pd.DataFrame,
) -> None:
    """
    Unknown categorical values should not cause
    inference-time transformation failures.
    """

    data_split = create_train_test_split(
        processed_dataframe
    )

    preprocessor = build_preprocessor()

    preprocessor.fit(data_split.X_train)

    sample = (
        data_split.X_test
        .iloc[[0]]
        .copy()
    )

    sample["cp"] = 999

    transformed_sample = preprocessor.transform(
        sample
    )

    assert transformed_sample.shape[0] == 1
