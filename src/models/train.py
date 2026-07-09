from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.config import RANDOM_STATE
from src.data.preprocess import build_preprocessor


def build_logistic_regression_pipeline() -> Pipeline:
    """
    Build a complete preprocessing and Logistic Regression pipeline.
    """

    return Pipeline(
        steps=[
            (
                "preprocessor",
                build_preprocessor(),
            ),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


def build_random_forest_pipeline() -> Pipeline:
    """
    Build a complete preprocessing and Random Forest pipeline.
    """

    return Pipeline(
        steps=[
            (
                "preprocessor",
                build_preprocessor(),
            ),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=200,
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def build_baseline_models() -> dict[str, Pipeline]:
    """
    Build all baseline model pipelines.
    """

    return {
        "logistic_regression": (
            build_logistic_regression_pipeline()
        ),
        "random_forest": (
            build_random_forest_pipeline()
        ),
    }
