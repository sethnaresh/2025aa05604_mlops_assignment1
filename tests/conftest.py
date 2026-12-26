"""Fixtures shared by all tests."""

import pytest

from tests.stub_model import build_stub_bundle, synthetic_patients


@pytest.fixture
def patient() -> dict:
    """A valid patient whose values lie inside the real training ranges."""
    return {
        "age": 57,
        "sex": 1,
        "cp": 4,
        "trestbps": 140,
        "chol": 241,
        "fbs": 0,
        "restecg": 0,
        "thalach": 123,
        "exang": 1,
        "oldpeak": 0.2,
        "slope": 2,
        "ca": 0,
        "thal": 7,
    }


@pytest.fixture(scope="session")
def stub_model_dir(tmp_path_factory):
    """Directory holding a small stand-in model bundle."""
    path = tmp_path_factory.mktemp("stub-model")
    build_stub_bundle(path)
    return path


@pytest.fixture
def synthetic_data():
    """200 schema-valid rows with a binary target, for fast training tests."""
    return synthetic_patients()
