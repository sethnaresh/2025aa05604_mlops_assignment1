"""Prometheus metrics and the drift score."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient

from heart_disease import config
from heart_disease.api.main import create_app
from heart_disease.api.monitoring import MIN_DRIFT_VALUES, Monitoring
from heart_disease.bundle import decide

STATS = {
    name: {"mean": 50.0, "std": 10.0, "min": 0.0, "max": 100.0} for name in config.NUMERIC_FEATURES
}
RESULT = decide(0.7, threshold=0.4)


@pytest.fixture
def client(stub_model_dir):
    with TestClient(create_app(stub_model_dir)) as test_client:
        yield test_client


def record_ages(monitoring, ages, stats=STATS):
    for age in ages:
        monitoring.record_prediction({"age": age}, RESULT, stats)


def drift(monitoring, feature="age"):
    return monitoring.registry.get_sample_value("heart_input_drift_score", {"feature": feature})


def test_metrics_change_after_requests(client, patient):
    client.post("/predict", json=patient)
    client.post("/predict", json={**patient, "age": -1})
    client.post("/predict", json={**patient, "chol": 700})
    value = client.app.state.monitoring.registry.get_sample_value

    def requests(status):
        labels = {"method": "POST", "endpoint": "/predict", "status": status}
        return value("heart_api_requests_total", labels)

    assert (requests("200"), requests("422")) == (2, 1)
    assert value("heart_api_request_duration_seconds_count", {"endpoint": "/predict"}) == 3
    outcomes = [value("heart_predictions_total", {"outcome": o}) for o in config.LABELS.values()]
    assert sum(outcomes) == 2  # the invalid request is not a prediction
    assert value("heart_prediction_probability_count") == 2
    assert value("heart_input_out_of_range_total", {"feature": "chol"}) == 1
    assert value("heart_model_loaded") == 1
    assert 'heart_model_info{model_name="stub",model_version="stub-' in client.get("/metrics").text


def test_unmatched_paths_and_methods_do_not_create_series(client):
    for number in range(5):
        assert client.get(f"/random-{number}").status_code == 404
        client.request(f"WORD{number}", "/predict")
    text = client.get("/metrics").text
    assert "random-" not in text
    assert "WORD" not in text
    assert 'heart_api_requests_total{endpoint="unmatched",method="GET",status="404"} 5.0' in text
    assert 'heart_api_requests_total{endpoint="/predict",method="OTHER",status="405"} 5.0' in text


def test_drift_score_appears_after_30_values():
    monitoring = Monitoring()
    record_ages(monitoring, [60] * (MIN_DRIFT_VALUES - 1))
    assert drift(monitoring) is None
    record_ages(monitoring, [60])
    assert drift(monitoring) == pytest.approx(1.0)  # (60 - 50) / 10


def test_drift_score_uses_only_the_recent_window():
    monitoring = Monitoring(drift_window=40)
    record_ages(monitoring, [90] * 40)
    assert drift(monitoring) == pytest.approx(4.0)
    record_ages(monitoring, [45] * 40)
    assert drift(monitoring) == pytest.approx(-0.5)


def test_drift_score_skips_missing_values():
    monitoring = Monitoring()
    for _ in range(MIN_DRIFT_VALUES):
        monitoring.record_prediction({"age": 50, "ca": None}, RESULT, STATS)
    assert drift(monitoring, "age") == pytest.approx(0.0)
    assert drift(monitoring, "ca") is None


def test_no_drift_score_when_training_values_never_varied():
    monitoring = Monitoring()
    record_ages(monitoring, [60] * 40, {**STATS, "age": {**STATS["age"], "std": 0.0}})
    assert drift(monitoring) is None


def test_training_limits_are_inside_the_range():
    monitoring = Monitoring()
    assert monitoring.record_prediction({"age": 100}, RESULT, STATS) == []
    assert monitoring.record_prediction({"age": 101}, RESULT, STATS) == [
        "age=101 is outside the training range 0 to 100"
    ]


def test_drift_window_is_used_only_while_holding_the_lock():
    monitoring = Monitoring()
    lock_held = []

    class WatchedWindow(deque):
        """Notes whether the lock is held whenever a value is added or the window is read."""

        def append(self, value):
            lock_held.append(monitoring._lock.locked())
            super().append(value)

        def __iter__(self):
            lock_held.append(monitoring._lock.locked())
            return super().__iter__()

    monitoring._recent["age"] = WatchedWindow(maxlen=100)
    record_ages(monitoring, [50] * MIN_DRIFT_VALUES)
    assert lock_held == [True] * (MIN_DRIFT_VALUES + 1)  # 30 additions, then one mean


def test_predictions_from_several_threads_are_all_counted():
    # A lost lock would show up here only by luck; the test above checks the lock itself.
    monitoring = Monitoring(drift_window=1000)
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda age: record_ages(monitoring, [age]), [40, 60] * 500))
    counted = monitoring.registry.get_sample_value(
        "heart_predictions_total", {"outcome": "disease"}
    )
    assert counted == 1000
    assert drift(monitoring) == pytest.approx(0.0)


def test_window_smaller_than_the_minimum_is_rejected():
    with pytest.raises(ValueError, match="DRIFT_WINDOW"):
        Monitoring(drift_window=10)
