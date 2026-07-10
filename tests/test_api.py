import pytest
from fastapi.testclient import TestClient

from src.api.app import app

VALID_PATIENT = {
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


@pytest.fixture
def client():
    """
    Create a test client with application lifespan enabled.
    """

    with TestClient(app) as test_client:
        yield test_client


def test_health_endpoint(client: TestClient) -> None:
    """
    Health endpoint should confirm that the model is loaded.
    """

    response = client.get("/health")

    assert response.status_code == 200

    body = response.json()

    assert body["status"] == "healthy"
    assert body["model_loaded"] is True

    assert (
        body["model_name"]
        == "heart-disease-classifier"
    )


def test_predict_endpoint(
    client: TestClient,
) -> None:
    """
    A valid patient should receive a valid prediction.
    """

    response = client.post(
        "/predict",
        json=VALID_PATIENT,
    )

    assert response.status_code == 200

    body = response.json()

    assert body["prediction"] in [0, 1]

    assert body["prediction_label"] in [
        "No Heart Disease",
        "Heart Disease",
    ]

    assert (
        0.0
        <= body["probability_no_heart_disease"]
        <= 1.0
    )

    assert (
        0.0
        <= body["probability_heart_disease"]
        <= 1.0
    )


def test_prediction_probabilities_sum_to_one(
    client: TestClient,
) -> None:
    """
    Returned class probabilities should sum to one.
    """

    response = client.post(
        "/predict",
        json=VALID_PATIENT,
    )

    body = response.json()

    probability_sum = (
        body["probability_no_heart_disease"]
        + body["probability_heart_disease"]
    )

    assert probability_sum == pytest.approx(
        1.0,
        abs=1e-5,
    )


def test_missing_feature_is_rejected(
    client: TestClient,
) -> None:
    """
    Requests with missing required features should fail.
    """

    invalid_patient = VALID_PATIENT.copy()

    invalid_patient.pop("age")

    response = client.post(
        "/predict",
        json=invalid_patient,
    )

    assert response.status_code == 422


def test_invalid_category_is_rejected(
    client: TestClient,
) -> None:
    """
    Unknown categorical values should fail validation.
    """

    invalid_patient = VALID_PATIENT.copy()

    invalid_patient["cp"] = 999

    response = client.post(
        "/predict",
        json=invalid_patient,
    )

    assert response.status_code == 422


def test_invalid_age_is_rejected(
    client: TestClient,
) -> None:
    """
    Impossible age values should fail validation.
    """

    invalid_patient = VALID_PATIENT.copy()

    invalid_patient["age"] = -1

    response = client.post(
        "/predict",
        json=invalid_patient,
    )

    assert response.status_code == 422

def test_metrics_endpoint(
    client: TestClient,
) -> None:
    """
    Metrics endpoint should expose monitoring information.
    """

    response = client.get("/metrics")

    assert response.status_code == 200

    body = response.json()

    assert (
        body["model_name"]
        == "heart-disease-classifier"
    )

    assert body["total_predictions"] >= 0
    assert body["prediction_class_0"] >= 0
    assert body["prediction_class_1"] >= 0
    assert body["prediction_errors"] >= 0

    assert (
        body["average_prediction_latency_ms"]
        >= 0
    )


def test_prediction_updates_metrics(
    client: TestClient,
) -> None:
    """
    A successful prediction should increment the
    prediction counter.
    """

    before_response = client.get("/metrics")

    before_count = (
        before_response.json()[
            "total_predictions"
        ]
    )

    prediction_response = client.post(
        "/predict",
        json=VALID_PATIENT,
    )

    assert prediction_response.status_code == 200

    after_response = client.get("/metrics")

    after_count = (
        after_response.json()[
            "total_predictions"
        ]
    )

    assert after_count == before_count + 1

def test_prometheus_endpoint(
    client: TestClient,
) -> None:
    """
    Prometheus endpoint should expose text metrics.
    """

    response = client.get("/prometheus")

    assert response.status_code == 200

    assert (
        "text/plain"
        in response.headers["content-type"]
    )

    body = response.text

    assert (
        "heart_disease_predictions_total"
        in body
    )

    assert (
        "heart_disease_prediction_errors_total"
        in body
    )

    assert (
        "heart_disease_prediction_latency_seconds"
        in body
    )


def test_prediction_updates_prometheus_metrics(
    client: TestClient,
) -> None:
    """
    Successful predictions should update Prometheus metrics.
    """

    before_response = client.get("/prometheus")

    assert before_response.status_code == 200

    prediction_response = client.post(
        "/predict",
        json=VALID_PATIENT,
    )

    assert prediction_response.status_code == 200

    after_response = client.get("/prometheus")

    assert after_response.status_code == 200

    assert (
        "heart_disease_predictions_total"
        in after_response.text
    )

    assert (
        'heart_disease_predictions_by_class_total{'
        in after_response.text
    )
