"""Build a small STAND-IN model from synthetic data.

It lets the API, the tests and the Docker image work before the real model exists. Its
numbers mean nothing, and its version starts with "stub" so it cannot pass for the real
model. To write one to disk for local API or Docker work:

    python -m tests.stub_model            # writes build/stub-model/
"""

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from heart_disease import config
from heart_disease.bundle import save_bundle


def synthetic_patients(n: int = 200, seed: int = config.RANDOM_SEED) -> pd.DataFrame:
    """Random, schema-valid patients. The target rises with oldpeak and ca."""
    rng = np.random.default_rng(seed)
    columns = {}
    for feature in config.FEATURES:
        if feature.name == "ca":
            columns[feature.name] = rng.integers(0, 4, n)
        elif feature.kind == "numeric":
            middle = (feature.low + feature.high) / 2
            spread = (feature.high - feature.low) / 8
            columns[feature.name] = rng.normal(middle, spread, n).clip(feature.low, feature.high)
        else:
            columns[feature.name] = rng.choice(feature.categories, n)
    frame = pd.DataFrame(columns).astype("float64")
    score = (frame["oldpeak"] - 5) + (frame["ca"] - 1.5) + rng.normal(0, 1, n)
    frame[config.TARGET] = (score > 0).astype(int)
    return frame


def build_stub_bundle(model_dir: Path) -> dict[str, Any]:
    """Fit the stand-in model, save it as a bundle and return its metadata."""
    data = synthetic_patients()
    pipeline = make_pipeline(SimpleImputer(), StandardScaler(), LogisticRegression())
    pipeline.fit(data[config.FEATURE_NAMES], data[config.TARGET])
    stats = data[config.NUMERIC_FEATURES].agg(["mean", "std", "min", "max"]).to_dict()
    metadata = {
        "release": "stub",
        "model_name": "stub",
        "threshold": 0.4,
        "feature_names": config.FEATURE_NAMES,
        "training_stats": stats,
    }
    return save_bundle(pipeline, metadata, model_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=config.PROJECT_ROOT / "build" / "stub-model")
    args = parser.parse_args()
    print(f"wrote {build_stub_bundle(args.out)['model_version']} to {args.out}")
