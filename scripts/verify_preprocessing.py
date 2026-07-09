import pandas as pd

from src.config import PROCESSED_DATA_PATH
from src.data.preprocess import (
    build_preprocessor,
    create_train_test_split,
)


def main() -> None:
    """
    Verify train-test splitting and preprocessing.
    """

    print(
        f"Loading processed dataset: "
        f"{PROCESSED_DATA_PATH}"
    )

    df = pd.read_csv(PROCESSED_DATA_PATH)

    print(f"Dataset shape: {df.shape}")

    data_split = create_train_test_split(df)

    print("\n" + "=" * 60)
    print("TRAIN-TEST SPLIT VERIFICATION")
    print("=" * 60)

    print(
        f"Training rows: {len(data_split.X_train)}"
    )
    print(
        f"Test rows:     {len(data_split.X_test)}"
    )

    print("\nTraining target distribution:")

    train_distribution = (
        data_split.y_train
        .value_counts()
        .sort_index()
    )

    for target, count in train_distribution.items():
        print(f"  - Class {target}: {count}")

    print("\nTest target distribution:")

    test_distribution = (
        data_split.y_test
        .value_counts()
        .sort_index()
    )

    for target, count in test_distribution.items():
        print(f"  - Class {target}: {count}")

    print("\nTraining missing values:")
    print(
        data_split.X_train
        .isna()
        .sum()
        .loc[
            lambda values: values > 0
        ]
    )

    preprocessor = build_preprocessor()

    transformed_train = (
        preprocessor.fit_transform(
            data_split.X_train
        )
    )

    transformed_test = (
        preprocessor.transform(
            data_split.X_test
        )
    )

    print("\n" + "=" * 60)
    print("PREPROCESSING VERIFICATION")
    print("=" * 60)

    print(
        "Transformed training shape: "
        f"{transformed_train.shape}"
    )

    print(
        "Transformed test shape:     "
        f"{transformed_test.shape}"
    )

    print(
        "Output feature count:       "
        f"{len(preprocessor.get_feature_names_out())}"
    )

    print("\nGenerated feature names:")

    for feature_name in (
        preprocessor.get_feature_names_out()
    ):
        print(f"  - {feature_name}")

    print("\nVerification status: PASSED")
    print("=" * 60)


if __name__ == "__main__":
    main()
