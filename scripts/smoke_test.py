"""Check a running API over HTTP. Exits 1 if anything is wrong.

    python scripts/smoke_test.py --url http://localhost:8000

Uses the standard library only, so it runs on any machine with Python. It does not check
which class each sample receives, because that depends on the trained model.
"""

import argparse
import http.client
import json
import sys
import time
from pathlib import Path
from urllib.parse import urlsplit

SAMPLES = Path(__file__).resolve().parents[1] / "samples"
RESPONSE_KEYS = {
    "prediction",
    "label",
    "confidence",
    "probability",
    "threshold",
    "model_version",
    "request_id",
    "warnings",
}


class SmokeTestError(Exception):
    pass


def check(condition: bool, message: str) -> None:
    # Not "assert": python -O would skip it.
    if not condition:
        raise SmokeTestError(message)


def call(connection, method: str, path: str, body: dict | None = None) -> tuple[int, str]:
    """Send one request. Reusing one connection avoids a 2-second wait per request on
    Windows, where "localhost" tries IPv6 first and the container listens on IPv4 only."""
    payload = None if body is None else json.dumps(body)
    connection.request(method, path, payload, {"Content-Type": "application/json"})
    response = connection.getresponse()
    return response.status, response.read().decode("utf-8")


def wait_until_ready(connection, timeout: float) -> dict:
    deadline = time.monotonic() + timeout
    while True:
        try:
            status, text = call(connection, "GET", "/ready")
            if status == 200:
                return json.loads(text)
            problem = f"/ready returned {status}: {text}"
        except (OSError, http.client.HTTPException) as error:
            connection.close()
            problem = repr(error)
        check(time.monotonic() < deadline, f"not ready after {timeout:g} s; last: {problem}")
        time.sleep(1)


def check_prediction(connection, sample: Path, version: str) -> None:
    patient = json.loads(sample.read_text(encoding="utf-8"))
    status, text = call(connection, "POST", "/predict", patient)
    check(status == 200, f"{sample.name}: expected 200, got {status}: {text}")
    result = json.loads(text)
    check(set(result) == RESPONSE_KEYS, f"{sample.name}: unexpected keys {sorted(result)}")
    probability, threshold = result["probability"], result["threshold"]
    check(0 <= probability <= 1, f"{sample.name}: probability {probability} not in 0 to 1")
    expected = int(probability >= threshold)
    check(result["prediction"] == expected, f"{sample.name}: prediction ignores the threshold")
    check(result["label"] == ("no_disease", "disease")[expected], f"{sample.name}: wrong label")
    confidence = probability if expected else 1 - probability
    check(abs(result["confidence"] - confidence) < 1e-9, f"{sample.name}: wrong confidence")
    check(result["model_version"] == version, f"{sample.name}: model version differs from /ready")
    print(f"ok  {sample.name}: {json.dumps(result)}")


def run(url: str, timeout: float, allow_stub: bool) -> None:
    parts = urlsplit(url)
    check(parts.scheme == "http" and bool(parts.hostname), f"not an http:// URL: {url}")
    connection = http.client.HTTPConnection(parts.hostname, parts.port or 80, timeout=10)

    version = wait_until_ready(connection, timeout)["model_version"]
    check(allow_stub or not version.startswith("stub-"), f"serving the stand-in model {version}")
    print(f"ok  /ready: model {version}")

    status, _ = call(connection, "GET", "/health")
    check(status == 200, f"/health returned {status}")
    print("ok  /health")

    for name in ("patient_high_risk.json", "patient_low_risk.json"):
        check_prediction(connection, SAMPLES / name, version)

    invalid = json.loads((SAMPLES / "patient_low_risk.json").read_text(encoding="utf-8"))
    invalid["age"] = -5
    status, _ = call(connection, "POST", "/predict", invalid)
    check(status == 422, f"invalid patient: expected 422, got {status}")
    print("ok  invalid patient rejected with 422")

    status, text = call(connection, "GET", "/metrics")
    check(status == 200 and "heart_predictions_total" in text, "/metrics lacks our metrics")
    print("ok  /metrics")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--timeout", type=float, default=60, help="seconds to wait for /ready")
    parser.add_argument("--allow-stub", action="store_true", help="accept the stand-in model")
    args = parser.parse_args()
    try:
        run(args.url, args.timeout, args.allow_stub)
    except (SmokeTestError, OSError, http.client.HTTPException, ValueError, KeyError) as error:
        print(f"SMOKE TEST FAILED: {type(error).__name__}: {error}", file=sys.stderr)
        return 1
    print("SMOKE TEST PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
