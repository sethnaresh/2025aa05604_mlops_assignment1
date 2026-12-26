import json

import pytest

from heart_disease import config
from heart_disease.bundle import BundleError, decide, load_bundle, to_frame
from tests.stub_model import build_stub_bundle


def test_probability_equal_to_threshold_is_positive():
    result = decide(0.35, threshold=0.35)
    assert (result.prediction, result.label, result.confidence) == (1, "disease", 0.35)


def test_confidence_is_the_probability_of_the_predicted_class():
    result = decide(0.2, threshold=0.35)
    assert (result.prediction, result.label) == (0, "no_disease")
    assert result.confidence == pytest.approx(0.8)


def test_to_frame_orders_columns_and_turns_none_into_nan(patient):
    patient["thal"] = None
    frame = to_frame([dict(reversed(patient.items()))])
    assert list(frame.columns) == config.FEATURE_NAMES
    assert frame["thal"].isna().all()
    assert frame["age"].iloc[0] == 57


def test_saved_bundle_loads_and_predicts(stub_model_dir, patient):
    bundle = load_bundle(stub_model_dir)
    [result] = bundle.predict([patient])
    assert 0.0 <= result.probability <= 1.0
    assert result.prediction == int(result.probability >= bundle.threshold)
    assert bundle.predict([]) == []


def test_missing_bundle_is_reported(tmp_path):
    with pytest.raises(BundleError, match="not found"):
        load_bundle(tmp_path)


def test_model_and_metadata_must_belong_together(tmp_path):
    build_stub_bundle(tmp_path)
    path = tmp_path / config.METADATA_FILENAME
    metadata = json.loads(path.read_text(encoding="utf-8"))
    metadata["model_sha256"] = "0" * 64
    path.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(BundleError, match="checksum"):
        load_bundle(tmp_path)
