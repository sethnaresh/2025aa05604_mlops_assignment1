"""Send synthetic patients to a running API, so the dashboard has something to show.

    python scripts/send_traffic.py --url http://localhost:8000 --count 200
    python scripts/send_traffic.py --url http://localhost:8000 --count 200 --shift

The patients are random numbers, not real people. By default they roughly follow the
training data, so the drift scores stay near 0. ``--shift`` sends older patients with higher
cholesterol, which should push those two scores above the alert level of 0.5. All requests
use one connection, so with several Kubernetes pods they all reach the same one.
"""

import argparse
import http.client
import json
import random
import sys
import time
from collections import Counter
from urllib.parse import urlsplit

INVALID_EVERY = 20  # one request in 20 is deliberately invalid, to show 422 responses


def clamp(value: float, low: float, high: float) -> float:
    """Keep a random value inside the range the API accepts."""
    return max(low, min(high, value))


def make_patient(rng: random.Random, shift: bool) -> dict:
    """One valid patient. Means and spreads are close to those of the Cleveland data."""
    age_shift, chol_shift = (12, 90) if shift else (0, 0)
    return {
        "age": round(clamp(rng.gauss(54.5 + age_shift, 9), 18, 100)),
        "sex": rng.choices([0, 1], [32, 68])[0],
        "cp": rng.choices([1, 2, 3, 4], [8, 17, 28, 47])[0],
        "trestbps": round(clamp(rng.gauss(131.5, 17.5), 70, 250)),
        "chol": round(clamp(rng.gauss(246.5 + chol_shift, 50), 80, 700)),
        "fbs": rng.choices([0, 1], [85, 15])[0],
        "restecg": rng.choices([0, 1, 2], [50, 1, 49])[0],
        "thalach": round(clamp(rng.gauss(149.5, 23), 50, 230)),
        "exang": rng.choices([0, 1], [67, 33])[0],
        # Clamping at 0 gives many patients exactly 0, as in the real data.
        "oldpeak": round(clamp(rng.gauss(0.85, 1.35), 0, 10), 1),
        "slope": rng.choices([1, 2, 3], [47, 46, 7])[0],
        "ca": rng.choices([0, 1, 2, 3, None], [57, 21, 12, 7, 3])[0],
        "thal": rng.choices([3, 6, 7, None], [54, 6, 38, 2])[0],
    }


def run(url: str, count: int, shift: bool, delay: float, seed: int) -> Counter:
    parts = urlsplit(url)
    if parts.scheme != "http" or not parts.hostname:
        raise ValueError(f"not an http:// URL: {url}")
    connection = http.client.HTTPConnection(parts.hostname, parts.port or 80, timeout=10)
    rng = random.Random(seed)
    statuses: Counter = Counter()
    for number in range(1, count + 1):
        patient = make_patient(rng, shift)
        expected = 200
        if number % INVALID_EVERY == 0:
            patient["age"] = -1
            expected = 422
        body = json.dumps(patient)
        connection.request("POST", "/predict", body, {"Content-Type": "application/json"})
        response = connection.getresponse()
        text = response.read().decode("utf-8")
        if response.status != expected:
            raise ValueError(
                f"request {number}: expected {expected}, got {response.status}: {text}"
            )
        statuses[response.status] += 1
        time.sleep(delay)
    return statuses


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--count", type=int, default=200)
    parser.add_argument("--shift", action="store_true", help="older patients, higher cholesterol")
    parser.add_argument("--delay", type=float, default=0.1, help="seconds between requests")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    try:
        statuses = run(args.url, args.count, args.shift, args.delay, args.seed)
    except (OSError, http.client.HTTPException, ValueError) as error:
        print(f"FAILED: {type(error).__name__}: {error}", file=sys.stderr)
        return 1
    print(f"sent {args.count} requests: {dict(statuses)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
