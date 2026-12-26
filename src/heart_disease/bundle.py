"""Save, load and apply the packaged model.

A bundle is a directory with two files: ``model.joblib`` (the fitted sklearn Pipeline,
preprocessing included) and ``metadata.json`` (threshold, versions, metrics, training
statistics). The command-line script and the API both predict through this module, so
they cannot apply different preprocessing or a different threshold.
"""

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from heart_disease import config

REQUIRED_METADATA = {
    "model_name",
    "model_version",
    "model_sha256",
    "threshold",
    "feature_names",
    "training_stats",
}


class BundleError(RuntimeError):
    """The model bundle is missing, incomplete or inconsistent."""


@dataclass(frozen=True)
class Prediction:
    prediction: int  # 1 if probability >= threshold, else 0
    label: str  # "disease" or "no_disease"
    probability: float  # P(disease)
    confidence: float  # probability of the predicted class


@dataclass(frozen=True)
class ModelBundle:
    pipeline: Any
    metadata: dict[str, Any]

    @property
    def threshold(self) -> float:
        return float(self.metadata["threshold"])

    def predict(self, records: Sequence[Mapping[str, Any]]) -> list[Prediction]:
        """Predict for a list of patients, each a mapping of feature name to value."""
        if not records:
            return []
        probabilities = self.pipeline.predict_proba(to_frame(records))[:, 1]
        return [decide(float(p), self.threshold) for p in probabilities]


def decide(probability: float, threshold: float) -> Prediction:
    """Turn P(disease) into a decision at the operating threshold."""
    prediction = int(probability >= threshold)
    confidence = probability if prediction == 1 else 1.0 - probability
    return Prediction(prediction, config.LABELS[prediction], probability, confidence)


def to_frame(records: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    """Build the model input: schema column order, float dtype, None becomes NaN."""
    return pd.DataFrame(list(records), columns=config.FEATURE_NAMES).astype("float64")


def save_bundle(pipeline: Any, metadata: Mapping[str, Any], model_dir: Path) -> dict[str, Any]:
    """Write both files and return the metadata with model_sha256 and model_version added."""
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / config.MODEL_FILENAME
    joblib.dump(pipeline, model_path, compress=3)
    digest = _sha256(model_path)
    full = {
        **metadata,
        "model_sha256": digest,
        "model_version": f"{metadata.get('release', config.MODEL_RELEASE)}-{digest[:8]}",
    }
    missing = REQUIRED_METADATA - full.keys()
    if missing:
        raise BundleError(f"metadata is missing {sorted(missing)}")
    text = json.dumps(full, indent=2, allow_nan=False) + "\n"
    (model_dir / config.METADATA_FILENAME).write_text(text, encoding="utf-8", newline="\n")
    return full


def load_bundle(model_dir: Path = config.MODEL_DIR) -> ModelBundle:
    """Load a bundle, checking that the two files exist and belong together.

    joblib files can run code when loaded: only load bundles this project produced.
    """
    model_path = Path(model_dir) / config.MODEL_FILENAME
    metadata_path = Path(model_dir) / config.METADATA_FILENAME
    for path in (model_path, metadata_path):
        if not path.is_file():
            raise BundleError(f"model bundle file not found: {path}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    missing = REQUIRED_METADATA - metadata.keys()
    if missing:
        raise BundleError(f"metadata is missing {sorted(missing)}")
    if metadata["feature_names"] != config.FEATURE_NAMES:
        raise BundleError("metadata feature_names do not match the code's feature schema")
    if metadata["model_sha256"] != _sha256(model_path):
        raise BundleError("model.joblib does not match the checksum in metadata.json")
    return ModelBundle(pipeline=joblib.load(model_path), metadata=metadata)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()
