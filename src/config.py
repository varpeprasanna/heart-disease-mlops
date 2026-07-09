from pathlib import Path


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

RAW_DATA_PATH = (
    RAW_DATA_DIR / "heart_disease_cleveland.csv"
)

PROCESSED_DATA_PATH = (
    PROCESSED_DATA_DIR / "heart_disease_processed.csv"
)

MODELS_DIR = PROJECT_ROOT / "models"

REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

MLFLOW_DB_PATH = PROJECT_ROOT / "mlflow.db"

MLFLOW_TRACKING_URI = (f"sqlite:///{MLFLOW_DB_PATH.as_posix()}")

MLFLOW_EXPERIMENT_NAME = (
    "heart-disease-classification"
)

EXPERIMENT_ARTIFACTS_DIR = (
    REPORTS_DIR / "experiment_artifacts"
)

PRODUCTION_MODEL_DIR = MODELS_DIR / "production"

PRODUCTION_MODEL_PATH = (
    PRODUCTION_MODEL_DIR
    / "heart_disease_pipeline.joblib"
)

MODEL_SELECTION_REPORT_PATH = (
    PRODUCTION_MODEL_DIR
    / "model_selection_report.json"
)

REGISTERED_MODEL_NAME = (
    "heart-disease-classifier"
)
# ============================================================
# DATASET CONFIGURATION
# ============================================================

TARGET_COLUMN = "target"

NUMERICAL_FEATURES = [
    "age",
    "trestbps",
    "chol",
    "thalach",
    "oldpeak",
]

CATEGORICAL_FEATURES = [
    "sex",
    "cp",
    "fbs",
    "restecg",
    "exang",
    "slope",
    "ca",
    "thal",
]

FEATURE_COLUMNS = (
    NUMERICAL_FEATURES + CATEGORICAL_FEATURES
)


# ============================================================
# TRAINING CONFIGURATION
# ============================================================

TEST_SIZE = 0.20
RANDOM_STATE = 42