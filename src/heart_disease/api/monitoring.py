"""Prometheus metrics, including a simple input drift score.

True outcomes arrive late or never, so live accuracy cannot be measured. What can be
watched is whether the patients being scored still look like the training patients.
"""

import threading
from collections import deque
from collections.abc import Mapping
from typing import Any

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest

from heart_disease import config
from heart_disease.bundle import ModelBundle, Prediction

# Below this many values the mean is too noisy to say anything about drift.
MIN_DRIFT_VALUES = 30

LATENCY_BUCKETS = (0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0)
PROBABILITY_BUCKETS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)

# Callers may send any word as the HTTP method; unknown ones share one label value so they
# cannot create unlimited series.
KNOWN_METHODS = {"GET", "HEAD", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"}


def method_label(method: str) -> str:
    return method if method in KNOWN_METHODS else "OTHER"


class Monitoring:
    """All metrics of one app. Each app has its own registry, so tests do not interfere."""

    def __init__(self, drift_window: int = 100):
        if drift_window < MIN_DRIFT_VALUES:
            raise ValueError(f"DRIFT_WINDOW must be at least {MIN_DRIFT_VALUES}")
        self.registry = CollectorRegistry()
        self.requests = Counter(
            "heart_api_requests_total",
            "HTTP requests",
            ["method", "endpoint", "status"],
            registry=self.registry,
        )
        self.duration = Histogram(
            "heart_api_request_duration_seconds",
            "Time to answer a request",
            ["endpoint"],
            buckets=LATENCY_BUCKETS,
            registry=self.registry,
        )
        self.predictions = Counter(
            "heart_predictions_total", "Predictions made", ["outcome"], registry=self.registry
        )
        self.probability = Histogram(
            "heart_prediction_probability",
            "Predicted probability of disease",
            buckets=PROBABILITY_BUCKETS,
            registry=self.registry,
        )
        self.out_of_range = Counter(
            "heart_input_out_of_range_total",
            "Accepted values outside the training range",
            ["feature"],
            registry=self.registry,
        )
        self.drift = Gauge(
            "heart_input_drift_score",
            "(mean of recent values - training mean) / training standard deviation",
            ["feature"],
            registry=self.registry,
        )
        self.model_loaded = Gauge(
            "heart_model_loaded", "1 when the model is loaded, else 0", registry=self.registry
        )
        self.model_info = Gauge(
            "heart_model_info",
            "Always 1; the labels name the model being served",
            ["model_name", "model_version"],
            registry=self.registry,
        )
        # Start counters at 0: Prometheus rate() cannot see a series' first increment.
        for outcome in config.LABELS.values():
            self.predictions.labels(outcome)
        for feature in config.NUMERIC_FEATURES:
            self.out_of_range.labels(feature)

        # /predict runs in several threads, and these windows are shared between them.
        self._lock = threading.Lock()
        self._recent = {name: deque(maxlen=drift_window) for name in config.NUMERIC_FEATURES}

    def record_model(self, bundle: ModelBundle) -> None:
        self.model_loaded.set(1)
        self.model_info.labels(bundle.metadata["model_name"], bundle.metadata["model_version"]).set(
            1
        )

    def record_request(self, method: str, endpoint: str, status: int, seconds: float) -> None:
        self.requests.labels(method_label(method), endpoint, str(status)).inc()
        self.duration.labels(endpoint).observe(seconds)

    def record_prediction(
        self,
        record: Mapping[str, Any],
        result: Prediction,
        training_stats: Mapping[str, Mapping[str, float]],
    ) -> list[str]:
        """Update the prediction and input metrics. Returns a warning per unusual value."""
        self.predictions.labels(result.label).inc()
        self.probability.observe(result.probability)
        warnings = []
        for name in config.NUMERIC_FEATURES:
            value = record.get(name)
            if value is None:
                continue
            stats = training_stats[name]
            if not stats["min"] <= value <= stats["max"]:
                self.out_of_range.labels(name).inc()
                warnings.append(
                    f"{name}={value:g} is outside the training range "
                    f"{stats['min']:g} to {stats['max']:g}"
                )
            self._update_drift(name, value, stats)
        return warnings

    def _update_drift(self, name: str, value: float, stats: Mapping[str, float]) -> None:
        with self._lock:
            recent = self._recent[name]
            recent.append(value)
            if len(recent) >= MIN_DRIFT_VALUES and stats["std"] > 0:
                mean = sum(recent) / len(recent)
                self.drift.labels(name).set((mean - stats["mean"]) / stats["std"])

    def render(self) -> bytes:
        return generate_latest(self.registry)
