"""Predict from a JSON file with the packaged model.

    python -m heart_disease.predict --input samples/patient_high_risk.json

The file holds one patient (an object) or several (a list of objects).
"""

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

from heart_disease import config
from heart_disease.bundle import BundleError, load_bundle, to_frame
from heart_disease.data import feature_problems


def check_record(record: Any) -> list[str]:
    """Return the problems with one patient; an empty list means it is valid."""
    if not isinstance(record, dict):
        return ["must be a JSON object"]
    required = [f.name for f in config.FEATURES if not f.nullable]
    problems = [f"{name}: required" for name in required if name not in record]
    problems += [f"{name}: unknown field" for name in record if name not in config.FEATURE_NAMES]
    # bool is a kind of int in Python, so true would otherwise pass as 1.
    problems += [
        f"{name}: must be a number"
        for name, value in record.items()
        if value is not None and (isinstance(value, bool) or not isinstance(value, int | float))
    ]
    # The value check needs all columns to be present and numeric.
    return problems or feature_problems(to_frame([record]))


def predict_file(input_path: Path, model_dir: Path = config.MODEL_DIR) -> list[dict[str, Any]]:
    """Predict for every patient in the file. Raises ValueError if any of them is invalid."""
    # utf-8-sig also accepts the byte-order mark that Windows editors and PowerShell add.
    content = json.loads(Path(input_path).read_text(encoding="utf-8-sig"))
    records = content if isinstance(content, list) else [content]
    if not records:
        raise ValueError("the input file contains no patients")
    problems = [
        f"patient {number}: {problem}"
        for number, record in enumerate(records, start=1)
        for problem in check_record(record)
    ]
    if problems:
        raise ValueError("invalid input\n  " + "\n  ".join(problems))
    bundle = load_bundle(model_dir)
    return [
        {
            **asdict(prediction),
            "threshold": bundle.threshold,
            "model_version": bundle.metadata["model_version"],
        }
        for prediction in bundle.predict(records)
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description="Predict heart disease risk from a JSON file.")
    parser.add_argument("--input", type=Path, required=True, help="JSON object or list of objects")
    parser.add_argument("--model-dir", type=Path, default=config.MODEL_DIR)
    args = parser.parse_args()
    try:
        results = predict_file(args.input, args.model_dir)
    except (OSError, ValueError, BundleError) as error:  # invalid JSON is a ValueError
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
