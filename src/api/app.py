import json
import logging
from contextlib import asynccontextmanager
from time import perf_counter
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from src.api.schemas import (
    HealthResponse,
    PatientFeatures,
    PredictionResponse,
)
from src.config import PRODUCTION_MODEL_PATH
from src.monitoring.metrics import prediction_metrics

MODEL_NAME = "heart-disease-classifier"
MODEL: Any | None = None


logging.basicConfig(
    level=logging.INFO,
    format=(
        "%(asctime)s | %(levelname)s | "
        "%(name)s | %(message)s"
    ),
)

logger = logging.getLogger(
    "heart_disease_api"
)


def load_production_model() -> Any:
    """
    Load the complete production inference pipeline.
    """

    if not PRODUCTION_MODEL_PATH.exists():
        raise FileNotFoundError(
            "Production model artifact not found: "
            f"{PRODUCTION_MODEL_PATH}"
        )

    return joblib.load(PRODUCTION_MODEL_PATH)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Load the production model once during API startup.
    """

    global MODEL

    logger.info(
        "Loading production model from %s",
        PRODUCTION_MODEL_PATH,
    )

    MODEL = load_production_model()

    logger.info(
        "Production model loaded successfully."
    )

    yield

    MODEL = None

    logger.info(
        "Production model unloaded."
    )


app = FastAPI(
    title="Heart Disease Prediction API",
    description=(
        "Inference API for the production Heart Disease "
        "classification pipeline."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


@app.get(
    "/health",
    response_model=HealthResponse,
    tags=["Monitoring"],
)
def health_check() -> HealthResponse:
    """
    Report API and model availability.
    """

    return HealthResponse(
        status=(
            "healthy"
            if MODEL is not None
            else "unhealthy"
        ),
        model_loaded=MODEL is not None,
        model_name=MODEL_NAME,
    )


@app.get(
    "/metrics",
    tags=["Monitoring"],
)
def get_metrics() -> dict[str, Any]:
    """
    Return current inference monitoring metrics.
    """

    return {
        "model_name": MODEL_NAME,
        **prediction_metrics.snapshot(),
    }

@app.get(
    "/prometheus",
    tags=["Monitoring"],
)
def get_prometheus_metrics() -> Response:
    """
    Expose Prometheus-compatible application metrics.
    """

    return Response(
        content=generate_latest(),
        media_type=CONTENT_TYPE_LATEST,
    )

@app.post(
    "/predict",
    response_model=PredictionResponse,
    tags=["Prediction"],
)
def predict(
    patient: PatientFeatures,
) -> PredictionResponse:
    """
    Predict the presence of heart disease.
    """

    if MODEL is None:
        prediction_metrics.record_error()

        raise HTTPException(
            status_code=503,
            detail="Production model is not loaded.",
        )

    start_time = perf_counter()

    try:
        input_df = pd.DataFrame(
            [patient.model_dump()]
        )

        prediction = int(
            MODEL.predict(input_df)[0]
        )

        probabilities = MODEL.predict_proba(
            input_df
        )[0]

        latency_ms = (
            perf_counter() - start_time
        ) * 1000

        prediction_metrics.record_prediction(
            prediction=prediction,
            latency_ms=latency_ms,
        )

        log_record = {
            "event": "prediction_completed",
            "model_name": MODEL_NAME,
            "prediction": prediction,
            "probability_heart_disease": round(
                float(probabilities[1]),
                6,
            ),
            "latency_ms": round(
                latency_ms,
                3,
            ),
        }

        logger.info(
            json.dumps(log_record)
        )

        return PredictionResponse(
            prediction=prediction,
            prediction_label=(
                "Heart Disease"
                if prediction == 1
                else "No Heart Disease"
            ),
            probability_no_heart_disease=round(
                float(probabilities[0]),
                6,
            ),
            probability_heart_disease=round(
                float(probabilities[1]),
                6,
            ),
            model_name=MODEL_NAME,
        )

    except Exception:
        prediction_metrics.record_error()

        logger.exception(
            "Prediction processing failed."
        )

        raise HTTPException(
            status_code=500,
            detail="Prediction processing failed.",
        )
