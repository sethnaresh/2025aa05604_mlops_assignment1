# Heart disease risk: from data to a monitored API

A classifier trained on the UCI Heart Disease data (Cleveland), served by a FastAPI container, with
experiment tracking, tests, CI, Kubernetes manifests and Prometheus/Grafana monitoring.

- **Student:** `<STUDENT NAME / ID>`
- **Repository:** <https://github.com/sethnaresh/2025aa05604_mlops_assignment1>
- **Course:** MLOps (AIMLCZG523), Assignment 01

This is a teaching project, not a medical device. Do not use it for clinical decisions.

## Result

The chosen model is a logistic regression. It flags a patient when the risk score is at least 0.316,
the highest threshold that still gave a recall of 0.90 on out-of-fold training predictions.

| Model | CV ROC-AUC (std) | CV accuracy | CV precision | CV recall | CV F1 |
|---|---|---|---|---|---|
| Majority baseline | 0.500 (0.000) | 0.541 | 0.000 | 0.000 | 0.000 |
| **Logistic regression (chosen)** | **0.908 (0.018)** | 0.859 | 0.870 | 0.828 | 0.844 |
| Logistic regression + heart-rate feature | 0.908 (0.019) | 0.859 | 0.870 | 0.828 | 0.844 |
| Random forest | 0.898 (0.025) | 0.822 | 0.843 | 0.764 | 0.795 |

These are 5-fold means on the 242 training rows, at a threshold of 0.5. On the 61 held-out test rows,
at the chosen threshold, the final model had accuracy 0.820, precision 0.730, recall 0.964, F1 0.831
and ROC-AUC 0.958. The test set is small (one patient is about 1.6 points of accuracy), so the
cross-validated figures are the better estimate.

## Setup

Requires Python 3.13.5. Commands are for PowerShell, run from the repository root.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
```

On Linux or macOS, activate with `source .venv/bin/activate`.

## Run the pipeline

```powershell
python -m heart_disease.data       # download, verify the checksum, clean
python -m heart_disease.eda        # write the figures to reports/figures/
python -m heart_disease.train      # tune, compare, log to MLflow, save to models/
python -m heart_disease.predict --input samples/patient_high_risk.json
mlflow ui --backend-store-uri sqlite:///mlflow.db    # http://localhost:5000
```

`python -m heart_disease.data --skip-download` cleans a raw file that is already in `data/raw/`.
The EDA, with commentary, is in [notebooks/01_eda.ipynb](notebooks/01_eda.ipynb).

## Test

```powershell
python -m ruff check .
python -m ruff format --check .
python -m pytest --cov
```

## Serve the API

Without Docker:

```powershell
python -m uvicorn heart_disease.api.main:app --port 8000
```

With Docker:

```powershell
docker build -t heart-disease-api:1.0.0 .
docker run -d --name heart-api -p 127.0.0.1:8000:8000 heart-disease-api:1.0.0
python scripts/smoke_test.py --url http://localhost:8000
docker rm -f heart-api
```

If antivirus software or a proxy re-signs HTTPS traffic, `pip` fails inside the build with a
certificate error. Section 8 of [docs/DESIGN.md](docs/DESIGN.md) shows how to pass its root
certificate as a build secret.

| Endpoint | Purpose |
|---|---|
| `POST /predict` | Patient JSON in; prediction, confidence and probability out |
| `GET /health`, `GET /ready` | Liveness and readiness probes |
| `GET /metrics` | Prometheus metrics |
| `GET /docs` | Swagger UI |

```powershell
Invoke-RestMethod http://localhost:8000/predict -Method Post -ContentType application/json -InFile samples/patient_high_risk.json
```

`confidence` is the probability of the predicted class and `probability` is always the score for
disease. The threshold is below 0.5, so a borderline patient can be flagged with a confidence below 0.5.
The fields and their valid ranges are in section 5 of [docs/DESIGN.md](docs/DESIGN.md).

## Monitoring

```powershell
docker compose up -d
python scripts/send_traffic.py --count 200            # normal patients
python scripts/send_traffic.py --count 200 --shift    # older, higher cholesterol: drift rises
docker compose down
```

Prometheus is at http://localhost:9090 and Grafana at http://localhost:3000 (user `admin`; password
`admin` unless `GRAFANA_ADMIN_PASSWORD` is set). The API writes one JSON log line per request and never
logs patient values.

## Deploy to Kubernetes

Uses Docker Desktop's built-in cluster (Settings, Kubernetes, Enable Kubernetes) and the local image.

```powershell
kubectl config use-context docker-desktop
kubectl apply -f k8s/deployment.yaml -f k8s/service.yaml
kubectl rollout status deployment/heart-disease-api --timeout=180s
python scripts/smoke_test.py --url http://localhost:8080
```

If `kubectl` stops with `x509: certificate signed by unknown authority`, antivirus software is probably
re-signing the connection to the cluster. Leave certificate checks on and replace `kubectl` with
`.\scripts\kubectl.ps1`, which runs it from a container; the manifest paths then need forward slashes, as above.

The load balancer serves the API at http://localhost:8080. To remove it:
`kubectl delete -f k8s/service.yaml -f k8s/deployment.yaml`.

## CI

[.github/workflows/ci.yml](.github/workflows/ci.yml) runs lint, test, train and docker (build and smoke
test) in that order. Any failure stops the pipeline. Each run uploads the test reports, the model, the
MLflow store, the figures and the container logs.

## Layout

| Path | Contents |
|---|---|
| `src/heart_disease/` | Data, features, training, prediction; the API is in `api/` |
| `tests/` | Unit and API tests, and checks that the deployment files agree |
| `data/processed/` | Cleaned dataset |
| `models/` | Packaged pipeline and its metadata |
| `notebooks/`, `reports/` | Executed EDA notebook, figures, model comparison |
| `k8s/`, `monitoring/` | Kubernetes manifests; Prometheus and Grafana configuration |
| `docs/DESIGN.md` | Design decisions with reasons, and the interface contract |

Data: Janosi, Steinbrunn, Pfisterer and Detrano, *Heart Disease*, UCI Machine Learning Repository, 1989.
