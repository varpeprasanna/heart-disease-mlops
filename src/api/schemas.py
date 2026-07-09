from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class PatientFeatures(BaseModel):
    """
    Validated patient features accepted by the prediction API.

    Feature definitions follow the processed Cleveland Heart
    Disease dataset used to train the production model.
    """

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "age": 63,
                "sex": 1,
                "cp": 1,
                "trestbps": 145,
                "chol": 233,
                "fbs": 1,
                "restecg": 2,
                "thalach": 150,
                "exang": 0,
                "oldpeak": 2.3,
                "slope": 3,
                "ca": 0,
                "thal": 6,
            }
        }
    )

    age: float = Field(
        ...,
        gt=0,
        le=120,
        description="Age in years.",
    )

    sex: Literal[0, 1] = Field(
        ...,
        description="Sex category: 0 or 1.",
    )

    cp: Literal[1, 2, 3, 4] = Field(
        ...,
        description="Chest pain type.",
    )

    trestbps: float = Field(
        ...,
        gt=0,
        description="Resting blood pressure in mm Hg.",
    )

    chol: float = Field(
        ...,
        gt=0,
        description="Serum cholesterol in mg/dl.",
    )

    fbs: Literal[0, 1] = Field(
        ...,
        description="Fasting blood sugar indicator.",
    )

    restecg: Literal[0, 1, 2] = Field(
        ...,
        description="Resting ECG category.",
    )

    thalach: float = Field(
        ...,
        gt=0,
        description="Maximum heart rate achieved.",
    )

    exang: Literal[0, 1] = Field(
        ...,
        description="Exercise-induced angina indicator.",
    )

    oldpeak: float = Field(
        ...,
        ge=0,
        description="ST depression induced by exercise.",
    )

    slope: Literal[1, 2, 3] = Field(
        ...,
        description="Slope of the peak exercise ST segment.",
    )

    ca: Literal[0, 1, 2, 3] = Field(
        ...,
        description="Number of major vessels.",
    )

    thal: Literal[3, 6, 7] = Field(
        ...,
        description="Thalassemia category.",
    )


class PredictionResponse(BaseModel):
    """
    Prediction returned by the API.
    """

    prediction: int

    prediction_label: str

    probability_no_heart_disease: float

    probability_heart_disease: float

    model_name: str


class HealthResponse(BaseModel):
    """
    API health-check response.
    """

    status: str

    model_loaded: bool

    model_name: str
