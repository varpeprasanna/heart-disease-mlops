from dataclasses import asdict, dataclass
from threading import Lock

from prometheus_client import Counter, Histogram

PREDICTIONS_TOTAL = Counter(
    "heart_disease_predictions_total",
    "Total number of successful heart disease predictions.",
)

PREDICTIONS_BY_CLASS = Counter(
    "heart_disease_predictions_by_class_total",
    "Total number of predictions grouped by predicted class.",
    ["prediction_class"],
)

PREDICTION_ERRORS_TOTAL = Counter(
    "heart_disease_prediction_errors_total",
    "Total number of prediction-processing errors.",
)

PREDICTION_LATENCY_SECONDS = Histogram(
    "heart_disease_prediction_latency_seconds",
    "Prediction-processing latency in seconds.",
)


@dataclass
class MetricsSnapshot:
    """
    Snapshot of API inference metrics.
    """

    total_predictions: int
    prediction_class_0: int
    prediction_class_1: int
    prediction_errors: int
    average_prediction_latency_ms: float


class PredictionMetrics:
    """
    Thread-safe in-memory metrics collector.
    """

    def __init__(self) -> None:
        self._lock = Lock()

        self._total_predictions = 0
        self._prediction_class_0 = 0
        self._prediction_class_1 = 0
        self._prediction_errors = 0

        self._total_latency_ms = 0.0

    def record_prediction(
        self,
        prediction: int,
        latency_ms: float,
    ) -> None:
        """
        Record one successful prediction.
        """

        with self._lock:
            self._total_predictions += 1
            self._total_latency_ms += latency_ms

            if prediction == 0:
                self._prediction_class_0 += 1
            else:
                self._prediction_class_1 += 1

        PREDICTIONS_TOTAL.inc()

        PREDICTIONS_BY_CLASS.labels(
            prediction_class=str(prediction)
        ).inc()

        PREDICTION_LATENCY_SECONDS.observe(
            latency_ms / 1000
        )

    def record_error(self) -> None:
        """
        Record one prediction-processing error.
        """

        with self._lock:
            self._prediction_errors += 1

        PREDICTION_ERRORS_TOTAL.inc()

    def snapshot(self) -> dict[str, int | float]:
        """
        Return the current JSON metrics snapshot.
        """

        with self._lock:
            average_latency = 0.0

            if self._total_predictions > 0:
                average_latency = (
                    self._total_latency_ms
                    / self._total_predictions
                )

            snapshot = MetricsSnapshot(
                total_predictions=self._total_predictions,
                prediction_class_0=self._prediction_class_0,
                prediction_class_1=self._prediction_class_1,
                prediction_errors=self._prediction_errors,
                average_prediction_latency_ms=round(
                    average_latency,
                    3,
                ),
            )

            return asdict(snapshot)


prediction_metrics = PredictionMetrics()
