"""The API's behaviour, tested in-process with the stand-in model."""

import io
import json
import logging
import time

import pytest
from fastapi.testclient import TestClient

from heart_disease import config
from heart_disease.api.logging_config import LOGGER_NAME
from heart_disease.api.main import create_app
from heart_disease.api.schemas import PatientFeatures, PredictionResponse
from heart_disease.bundle import ModelBundle


@pytest.fixture
def client(stub_model_dir):
    # "with" runs the startup code, which loads the model.
    with TestClient(create_app(stub_model_dir)) as test_client:
        yield test_client


@pytest.fixture
def client_without_model(tmp_path):
    with TestClient(create_app(tmp_path)) as test_client:
        yield test_client


@pytest.fixture
def logs(client):
    """Collects what the API logs during the test, instead of stdout."""
    output = io.StringIO()
    [handler] = logging.getLogger(LOGGER_NAME).handlers
    handler.setStream(output)
    return output


# --- Predictions ---------------------------------------------------------------


def test_valid_prediction_has_every_field_and_follows_the_threshold(client, patient):
    response = client.post("/predict", json=patient)
    assert response.status_code == 200
    body = response.json()
    assert set(body) == set(PredictionResponse.model_fields)
    assert body["threshold"] == 0.4
    assert body["prediction"] == int(body["probability"] >= body["threshold"])
    assert body["label"] == config.LABELS[body["prediction"]]
    expected = body["probability"] if body["prediction"] else 1 - body["probability"]
    assert body["confidence"] == pytest.approx(expected)
    assert body["model_version"].startswith("stub-")


def test_api_gives_the_same_probability_as_the_bundle(client, patient):
    [expected] = client.app.state.bundle.predict([patient])
    assert client.post("/predict", json=patient).json()["probability"] == expected.probability


def test_both_classes_can_be_predicted(client, patient):
    # The stand-in model's risk rises with oldpeak and ca.
    low = client.post("/predict", json={**patient, "oldpeak": 0, "ca": 0}).json()
    high = client.post("/predict", json={**patient, "oldpeak": 10, "ca": 3}).json()
    assert (low["label"], high["label"]) == ("no_disease", "disease")


def test_ca_and_thal_may_be_null_or_omitted(client, patient):
    with_null = client.post("/predict", json={**patient, "ca": None, "thal": None})
    del patient["ca"], patient["thal"]
    omitted = client.post("/predict", json=patient)
    assert with_null.status_code == omitted.status_code == 200
    assert with_null.json()["probability"] == omitted.json()["probability"]


def test_unusual_but_valid_value_gives_a_warning(client, patient):
    assert not any("chol" in w for w in client.post("/predict", json=patient).json()["warnings"])
    warnings = client.post("/predict", json={**patient, "chol": 700}).json()["warnings"]
    assert any(w.startswith("chol=700 is outside the training range") for w in warnings)


# --- Invalid input -------------------------------------------------------------


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("age", 17),
        ("age", 101),
        ("age", None),
        ("age", "old"),
        ("cp", 0),
        ("thal", 4),
        ("ca", 4),
        ("ca", 1.5),
        ("unknown_field", 1),
    ],
)
def test_bad_value_gives_422(client, patient, field, value):
    response = client.post("/predict", json={**patient, field: value})
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"][:2] == ["body", field]


def test_missing_field_gives_422(client, patient):
    del patient["chol"]
    assert client.post("/predict", json=patient).status_code == 422


@pytest.mark.parametrize("field", config.FEATURE_NAMES)
def test_text_and_booleans_are_not_numbers(client, patient, field):
    for value in (str(patient[field]), True, False):
        response = client.post("/predict", json={**patient, field: value})
        assert response.status_code == 422, value
        assert [e["loc"] for e in response.json()["detail"]] == [["body", field]]


def test_whole_floats_are_accepted(client, patient):
    # Rows read from the cleaned CSV hold every value as a float.
    as_floats = client.post("/predict", json={name: float(v) for name, v in patient.items()})
    assert as_floats.status_code == 200
    expected = client.post("/predict", json=patient).json()["probability"]
    assert as_floats.json()["probability"] == expected


@pytest.mark.parametrize("bad", ["NaN", "Infinity", "not json"])
def test_unparsable_numbers_and_json_give_422(client, patient, bad):
    body = json.dumps(patient).replace("241", bad)
    assert bad in body
    response = client.post("/predict", content=body, headers={"Content-Type": "application/json"})
    assert response.status_code == 422


def test_unprintable_field_name_gives_422(client, patient):
    body = json.dumps({**patient, "\ud800": 1})
    response = client.post("/predict", content=body, headers={"Content-Type": "application/json"})
    assert response.status_code == 422


def test_schema_matches_the_shared_config():
    schema = PatientFeatures.model_json_schema()
    assert list(schema["properties"]) == config.FEATURE_NAMES
    for feature in config.FEATURES:
        field = schema["properties"][feature.name]
        # A nullable field is described as "anyOf: [the real type, null]".
        options = field.get("anyOf", [field])
        assert ({"type": "null"} in options) == feature.nullable, feature.name
        assert (feature.name in schema["required"]) != feature.nullable, feature.name
        if feature.kind == "numeric":
            limits = (options[0]["minimum"], options[0]["maximum"])
            assert limits == (feature.low, feature.high), feature.name
        else:
            assert tuple(options[0]["enum"]) == feature.categories, feature.name
        assert field["description"] == feature.description, feature.name


# --- Health and service pages --------------------------------------------------


def test_health_ready_index_and_docs(client):
    assert client.get("/health").json() == {"status": "ok"}
    ready = client.get("/ready").json()
    assert (ready["status"], ready["model_name"]) == ("ready", "stub")
    assert ready["model_version"].startswith("stub-")
    assert "Not a medical device" in client.get("/").json()["disclaimer"]
    assert client.get("/docs").status_code == 200


def test_without_a_model_the_app_is_alive_but_not_ready(client_without_model, patient):
    client = client_without_model
    assert client.get("/health").status_code == 200
    for response in (client.get("/ready"), client.post("/predict", json=patient)):
        assert response.status_code == 503
        assert response.json() == {"detail": "model not loaded"}
    assert "heart_model_loaded 0.0" in client.get("/metrics").text


def test_model_load_failure_is_explained_in_the_log(tmp_path, capsys):
    with TestClient(create_app(tmp_path)):
        pass
    # Also shows that log lines go to stdout, one JSON object per line.
    [line] = [json.loads(text) for text in capsys.readouterr().out.splitlines()]
    assert line["event"] == "model_load_failed"
    assert "not found" in line["error"]
    assert line["level"] == "ERROR"


# --- Request IDs and logs ------------------------------------------------------


def test_safe_request_id_is_kept(client, patient, logs):
    response = client.post("/predict", json=patient, headers={"X-Request-ID": "abc-123"})
    assert response.headers["X-Request-ID"] == response.json()["request_id"] == "abc-123"
    assert json.loads(logs.getvalue())["request_id"] == "abc-123"


@pytest.mark.parametrize("unsafe", ["", "has space", 'x"y', "a" * 65, "a;b"])
def test_unsafe_request_id_is_replaced(client, unsafe):
    returned = client.get("/health", headers={"X-Request-ID": unsafe}).headers["X-Request-ID"]
    assert returned != unsafe
    assert len(returned) == 36  # a UUID


def test_prediction_log_has_the_agreed_fields_and_no_patient_values(client, patient, logs):
    # Values that cannot appear by accident in a timestamp, duration or ID.
    patient.update(age=57.1234567, trestbps=140.7654321, chol=241.1357913, thalach=123.9753197)
    client.post("/predict?age=57.1234567", json=patient)
    output = logs.getvalue()
    line = json.loads(output.splitlines()[-1])
    assert set(line) == {
        "timestamp",
        "level",
        "event",
        "request_id",
        "method",
        "path",
        "status",
        "duration_ms",
        "prediction",
        "probability",
        "model_version",
    }
    assert (line["method"], line["path"], line["status"]) == ("POST", "/predict", 200)
    for name in ("age", "trestbps", "chol", "thalach"):
        assert str(patient[name]) not in output


def test_log_never_contains_the_requested_url(client, logs):
    client.get("/predict/57/chol=241?age=57")
    client.request("CHOL241", "/predict")
    unmatched, wrong_method = [json.loads(line) for line in logs.getvalue().splitlines()]
    assert (unmatched["path"], unmatched["status"]) == ("unmatched", 404)
    assert (wrong_method["path"], wrong_method["method"]) == ("/predict", "OTHER")
    assert "chol" not in logs.getvalue().lower()


def test_server_messages_never_contain_the_requested_url(client, caplog):
    output = io.StringIO()
    logging.getLogger("uvicorn").handlers[0].setStream(output)
    for name in ("uvicorn.error", "uvicorn.access"):
        caplog.set_level(1, name)  # as with "--log-level trace"
    logging.getLogger("uvicorn.access").info('"GET /predict?chol=241 HTTP/1.1" 405')
    server = logging.getLogger("uvicorn.error")
    server.info('%s - "WebSocket %s" 403', "127.0.0.1", "/predict?chol=241")
    server.debug("< GET %s HTTP/1.1", "/predict?chol=241")
    server.info("Shutting down")
    assert [json.loads(line)["event"] for line in output.getvalue().splitlines()] == [
        "Shutting down"
    ]


def test_latency_is_in_seconds_in_metrics_and_milliseconds_in_logs(
    client, patient, logs, monkeypatch
):
    predict = ModelBundle.predict

    def slow_predict(self, records):
        time.sleep(0.05)
        return predict(self, records)

    monkeypatch.setattr(ModelBundle, "predict", slow_predict)
    client.post("/predict", json=patient)
    seconds = client.app.state.monitoring.registry.get_sample_value(
        "heart_api_request_duration_seconds_sum", {"endpoint": "/predict"}
    )
    assert 0.04 < seconds < 5  # 50 ms recorded in milliseconds would be about 50
    assert json.loads(logs.getvalue())["duration_ms"] == pytest.approx(seconds * 1000, abs=0.01)


def test_validation_log_has_only_known_field_names(client, patient, logs):
    client.post("/predict", json={**patient, "age": 5757575, "Jane Doe": 1})
    output = logs.getvalue()
    assert json.loads(output.splitlines()[-1])["invalid_fields"] == ["age"]
    assert "5757575" not in output
    assert "Jane Doe" not in output


def test_unexpected_error_gives_500_without_leaking_values(client, patient, logs, monkeypatch):
    def fail(self, records):
        raise ValueError(f"cannot use {records[0]['chol']}")

    monkeypatch.setattr("heart_disease.bundle.ModelBundle.predict", fail)
    response = client.post("/predict", json={**patient, "chol": 241.1357913})
    assert response.status_code == 500
    assert response.headers["X-Request-ID"]
    output = logs.getvalue()
    assert "ValueError" in output
    assert "241.1357913" not in output
    assert (
        'heart_api_requests_total{endpoint="/predict",method="POST",status="500"} 1.0'
        in client.get("/metrics").text
    )


def test_successful_probes_are_not_logged_at_info(client, logs):
    for path in ("/health", "/ready", "/metrics"):
        client.get(path)
    assert logs.getvalue() == ""
