# Design and interface contract

Student: `<STUDENT NAME / ID>`. Repository: <https://github.com/sethnaresh/2025aa05604_mlops_assignment1>.

This document is the agreement between the people building the project. If the code and this
document disagree, fix one of them in the same change.

Owners: **Lead** (shared contract), **A** (data and model), **B** (serving and operations),
**Integration** (coordinator and student, after A and B finish). Every file has one owner. If you
need a change in a file you do not own, report it; do not edit it.

## 1. Architecture

```mermaid
flowchart LR
  UCI[(UCI Cleveland file)] -->|data.py: checksum, clean| CSV[(cleaned CSV)]
  CSV --> EDA[eda.py and notebook]
  CSV -->|train.py: split first| TR[Tune by 5-fold CV on training split]
  TR -->|every run| ML[(MLflow: SQLite and artifacts)]
  TR --> TH[Choose model and threshold out-of-fold] --> TE[Score test split once]
  TE --> B[models/: model.joblib and metadata.json]
  B --> CLI[predict.py]
  B --> IMG[Docker image: FastAPI]
  IMG --> K8S[Kubernetes: 2 pods, LoadBalancer]
  IMG --> CMP[docker compose] --> PROM[Prometheus] --> GRAF[Grafana]
  GH[GitHub Actions] -->|lint, test, train, build, smoke test| IMG
```

Training and serving share three things: `config.py` (schema), `bundle.py` (load and predict)
and the fitted sklearn Pipeline inside `model.joblib`. Preprocessing is never re-implemented
in the API.

## 2. Key decisions

| # | Decision | Reason |
|---|---|---|
| 1 | Use the 303-row Cleveland file, verified by SHA-256 | It is the only site with nearly complete columns. Other sites miss most `ca` and `thal` values. The checksum detects a changed or truncated download. |
| 2 | Leave the 6 missing cells (`ca` 4, `thal` 2) empty in the cleaned CSV; impute inside the Pipeline | Imputing before the split would leak test information. It also lets the API accept a patient whose `ca` or `thal` is unknown. |
| 3 | Split 80/20, stratified, before anything is fitted. Tuning, model choice and threshold use the training split only. The test split is scored once, for the chosen model. | Prevents leakage and an optimistic test score. |
| 4 | One engineered feature: `hr_pct_predicted = thalach / (220 - age)` | Maximum heart rate falls with age, so the raw value confuses age with poor exercise response. 220 - age is the usual clinical estimate. The candidate `logreg_raw` omits it, which measures whether it helps. |
| 5 | Candidates: majority baseline, logistic regression (with and without the feature), random forest | One linear and one non-linear model, plus a floor. More complex models are hard to justify on about 242 training rows. |
| 6 | One-standard-error rule: take the simplest model whose mean CV ROC-AUC is within one standard error of the best | With 5 small folds, tiny differences are noise. A simpler model is easier to explain. |
| 7 | Operating threshold: the highest one whose out-of-fold recall is at least 0.90 | In screening, a missed patient costs more than a false alarm. Taking the highest such threshold avoids unnecessary false alarms. Out-of-fold predictions keep the test split unseen. |
| 8 | `confidence` is the probability of the predicted class; `probability` is always P(disease) | The brief asks for a confidence. Because the threshold can be below 0.5, a positive prediction can have confidence below 0.5. That is honest: it marks a borderline case flagged for safety. |
| 9 | joblib plus `metadata.json` for serving; MLflow keeps each run's model | The API image then does not need MLflow, which keeps it small. The metadata records the threshold, versions, metrics and checksum. |
| 10 | Input monitoring: a rolling mean-shift score per numeric feature and a counter of values outside the training range | True outcomes arrive late or never, so accuracy cannot be watched live. Shifts in the inputs can. The score is simple enough to explain. |
| 11 | Logs never contain patient feature values | They are health data. The request ID, status, latency and result are enough for operations. |
| 12 | Quality gate: training fails if the chosen model's CV ROC-AUC is below 0.80 | CI then fails on a bad model, not only on bad code. |
| 13 | Commit `models/` | It is a small file and a required deliverable, and lets a marker build the image without training. CI retrains and uses its own copy. |

This is a teaching project, not a medical device. The README and API description must say so.

## 3. Directory tree and owners

```text
heart-disease-mlops/
|-- .github/workflows/ci.yml                    B
|-- .dockerignore .env.example .gitattributes .gitignore   Lead
|-- constraints.txt pyproject.toml              Lead
|-- requirements.txt requirements-serve.txt requirements-dev.txt   Lead
|-- Dockerfile  docker-compose.yml              B
|-- README.md                                   Integration
|-- data/raw/                                   A  (git-ignored download)
|-- data/processed/heart_cleveland_clean.csv    A  (committed)
|-- docs/DESIGN.md                              Lead
|-- docs/report/                                Integration (final report)
|-- k8s/deployment.yaml service.yaml ingress.yaml          B
|-- models/model.joblib metadata.json           A  (generated, committed)
|-- monitoring/prometheus/prometheus.yml alerts.yml        B
|-- monitoring/grafana/provisioning/datasources/datasource.yml   B
|-- monitoring/grafana/provisioning/dashboards/dashboards.yml    B
|-- monitoring/grafana/dashboards/heart-api.json           B
|-- notebooks/01_eda.ipynb                      A  (executed)
|-- reports/figures/*.png  reports/model_comparison.csv    A  (generated, committed)
|-- samples/patient_high_risk.json patient_low_risk.json   B
|-- screenshots/                                Integration
|-- scripts/smoke_test.py  scripts/send_traffic.py         B
|-- src/heart_disease/
|   |-- __init__.py config.py bundle.py         Lead
|   |-- data.py features.py evaluate.py train.py eda.py predict.py   A
|   `-- api/__init__.py                         Lead
|       api/main.py schemas.py monitoring.py logging_config.py       B
`-- tests/
    |-- __init__.py conftest.py stub_model.py test_config.py test_bundle.py   Lead
    |-- test_data.py test_features.py test_evaluate.py test_train.py
    |   test_predict.py test_eda.py             A
    `-- test_api.py test_monitoring.py test_deploy_files.py          B
```

Delete a directory's `.gitkeep` once it has real content (except `data/raw/`).

## 4. Environment

- Python **3.13.5** everywhere: local, CI (`python-version: "3.13.5"`) and Docker
  (`python:3.13.5-slim-bookworm`). Change all three together.
- `requirements-serve.txt`: API image. `requirements.txt`: adds training, EDA and notebook.
  `requirements-dev.txt`: adds lint and tests. `constraints.txt` pins all transitive packages.

```powershell
# from the repository root
python -m venv .venv                       # already created on this machine
.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
```

Regenerate `constraints.txt` (Lead only) after changing a direct pin. Put the non-`-` lines of
the three requirements files in one temporary file, then:
`uv pip compile all.in --system-certs --universal --python-version 3.13 --no-annotate --no-header`.
Keep the two comment lines at the top.

Findings from testing these exact versions:

- **scikit-learn 1.10**: `LogisticRegression(C=...)` is deprecated. Use `alpha` (equal to `1/C`).
  Do not pass `penalty`.
- **MLflow 3.19**: `log_model` uses the `skops` format by default and rejects our pipeline
  ("untrusted types"). Pass `serialization_format="cloudpickle"`. It logs a warning about
  pickle, which is expected.
- **MLflow** with a SQLite store and a file artifact path works in folders with spaces when the
  artifact location is given as `Path(...).as_uri()`.
- **Notebook**: use `python -m nbconvert`, not `python -m jupyter nbconvert`. On this machine
  the second form starts Anaconda's copy, which has different libraries.
- **FastAPI TestClient** needs `httpx2` (already pinned), not `httpx`.
- **TLS**: Avast on this machine re-signs HTTPS traffic. `pip` works as is; `uv` needs
  `--system-certs`. Containers do not trust Avast's certificate, so see section 8. Never disable
  certificate checks (`--trusted-host` is not allowed).

Environment variables:

| Variable | Default | Used by |
|---|---|---|
| `MODEL_DIR` | `<root>/models` (`/app/models` in the image) | `config.py`, API, `predict.py` |
| `MLFLOW_TRACKING_URI` | `sqlite:///<root>/mlflow.db` | training |
| `LOG_LEVEL` | `INFO` | API |
| `DRIFT_WINDOW` | `100` | API (number of recent requests used for the drift score) |
| `GRAFANA_ADMIN_PASSWORD` | `admin` in compose, which binds to 127.0.0.1 only | docker compose |

Ports: API 8000 (container and compose), Kubernetes Service 8080 to 8000, Prometheus 9090,
Grafana 3000, MLflow UI 5000. Image: `heart-disease-api:1.0.0`.

## 5. Shared contract (Lead, implemented)

### 5.1 Feature schema (`heart_disease.config`)

The order below is the CSV and model input order. Codes are the original UCI codes.

| Name | Kind | Valid values | Nullable | Meaning |
|---|---|---|---|---|
| age | numeric | 18 to 100 | no | years |
| sex | binary | 0, 1 | no | 0 female, 1 male |
| cp | categorical | 1, 2, 3, 4 | no | chest pain type (4 = asymptomatic) |
| trestbps | numeric | 70 to 250 | no | resting blood pressure, mm Hg |
| chol | numeric | 80 to 700 | no | cholesterol, mg/dl |
| fbs | binary | 0, 1 | no | fasting blood sugar > 120 mg/dl |
| restecg | categorical | 0, 1, 2 | no | resting ECG result |
| thalach | numeric | 50 to 230 | no | maximum heart rate achieved |
| exang | binary | 0, 1 | no | exercise-induced angina |
| oldpeak | numeric | 0 to 10 | no | exercise ST depression |
| slope | categorical | 1, 2, 3 | no | ST segment slope |
| ca | numeric (whole number) | 0 to 3 | **yes** | major vessels seen by fluoroscopy |
| thal | categorical | 3, 6, 7 | **yes** | thallium scan result |

Ranges are inclusive and deliberately wider than the training data. Values inside the valid
range but outside the training range are accepted and reported as warnings. All 303 source rows
satisfy this schema. Target: `target` = 1 when the source `num` is above 0 (139 rows), else 0
(164 rows).

`config.py` also holds all paths, seeds and constants. Import them; do not repeat the values.

### 5.2 Model bundle (`heart_disease.bundle`)

```python
load_bundle(model_dir: Path = config.MODEL_DIR) -> ModelBundle      # raises BundleError
save_bundle(pipeline, metadata: Mapping, model_dir: Path) -> dict   # adds sha256 and version
decide(probability: float, threshold: float) -> Prediction          # positive if p >= threshold
to_frame(records) -> pd.DataFrame                                   # column order, None -> NaN
ModelBundle.predict(records: list[Mapping]) -> list[Prediction]
ModelBundle.pipeline / .metadata / .threshold
Prediction: prediction: int, label: str, probability: float, confidence: float
```

`load_bundle` also fails if the two files do not match each other or the feature schema.

### 5.3 `models/metadata.json`

A writes it through `save_bundle`. Values below are placeholders, not results. Keys marked `*`
are required by `load_bundle`; B may rely only on those. A must write all of them.

```json
{
  "release": "1.0.0",
  "model_name": "* one of logreg_raw | logreg | random_forest",
  "model_version": "* 1.0.0-<first 8 characters of model_sha256>, added by save_bundle",
  "model_sha256": "* added by save_bundle",
  "threshold": "* float, stored unrounded",
  "feature_names": "* config.FEATURE_NAMES",
  "training_stats": {"* age": {"mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0}},
  "best_params": {"model__alpha": 0.0},
  "cv_metrics": {"accuracy": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0, "roc_auc": 0.0,
                 "roc_auc_std": 0.0},
  "oof_metrics_at_threshold": {"accuracy": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0,
                               "roc_auc": 0.0},
  "test_metrics": {"accuracy": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0, "roc_auc": 0.0},
  "n_train": 0, "n_test": 0,
  "data_sha256": "SHA-256 of the cleaned CSV",
  "random_seed": 42,
  "mlflow_run_id": "...",
  "trained_at": "ISO 8601 UTC",
  "versions": {"python": "...", "scikit-learn": "...", "pandas": "...", "numpy": "..."}
}
```

`training_stats` has one entry for each of `config.NUMERIC_FEATURES`, computed on the training
split only and ignoring missing values. All numbers must be plain Python floats or ints.

### 5.4 Shared test fixtures (`tests/conftest.py`)

- `patient`: a valid patient dict. Copy or change it freely; each test gets a new one.
- `stub_model_dir`: a directory with a small stand-in bundle (threshold 0.4, version `stub-...`).
- `synthetic_data`: a 200-row DataFrame with the 13 features and `target`, both classes present.

## 6. Developer A: data and model

Command-line entry points, all run from the repository root:

```text
python -m heart_disease.data                    download, verify, clean, write the CSV
python -m heart_disease.data --skip-download    clean the raw file already present
python -m heart_disease.eda                     write all figures
python -m heart_disease.train                   tune, log, choose, evaluate, save the bundle
python -m heart_disease.predict --input samples/patient_high_risk.json
python -m nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb
python -m mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

Entry points exit non-zero with a clear message on failure. `samples/` belongs to B, so A's tests
must write their own input files.

**`data.py`**

```python
download_raw(url=config.DATA_URL, dest=config.RAW_DATA_PATH,
             expected_sha256=config.RAW_DATA_SHA256) -> Path
load_raw(path=config.RAW_DATA_PATH) -> pd.DataFrame       # RAW_COLUMNS, "?" -> NaN, float
clean(raw: pd.DataFrame) -> pd.DataFrame                  # FEATURE_NAMES + [TARGET]
validate(df: pd.DataFrame) -> None                        # ValueError naming column and problem
load_clean(path=config.CLEAN_DATA_PATH) -> pd.DataFrame   # float64 features, int target; validates
split(df) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]  # X_train, X_test, y_train, y_test
```

- Download with `urllib.request` and a timeout to a temporary name, check the hash, then rename.
  A hash mismatch must raise and leave no file at `dest`. If a valid file exists, skip the download.
- `clean` binarises the target, drops exact duplicate rows and keeps missing values. `validate`
  checks columns, ranges, categories, missing values in non-nullable columns, and the target.
- Write the CSV with `index=False, lineterminator="\n"`, so its hash is the same on all systems.

**`features.py`**

```python
add_hr_pct_predicted(X: pd.DataFrame) -> pd.DataFrame     # copy plus config.ENGINEERED_FEATURE
build_preprocessor(use_engineered: bool = True) -> ColumnTransformer
build_pipeline(model, use_engineered: bool = True) -> Pipeline  # [engineer,] preprocess, model
```

- Step names are `engineer` (only when used), `preprocess`, `model`. Tuning keys use `model__`.
- `add_hr_pct_predicted` is a module-level function wrapped in `FunctionTransformer`. A lambda
  would not load again.
- Numeric (plus the engineered feature): median imputer, then `StandardScaler`. Categorical:
  most-frequent imputer, then `OneHotEncoder` with explicit `categories` taken from the schema,
  because `restecg = 1` has only 4 rows and may be absent from a fold. Binary: most-frequent
  imputer. Trees do not need the scaling, but one shared preprocessor is easier to explain.

**`evaluate.py`**

```python
compute_metrics(y_true, proba, threshold) -> dict[str, float]  # accuracy precision recall f1 roc_auc
choose_threshold(y_true, proba, target_recall=config.TARGET_RECALL) -> float
plot_roc(y_true, proba, title, path) -> Path
plot_confusion(y_true, proba, threshold, title, path) -> Path
```

`choose_threshold` returns the highest observed probability whose recall under
`proba >= threshold` reaches the target. Never round it. Use the matplotlib `Agg` backend.

**`train.py`**

```python
train(data_path=config.CLEAN_DATA_PATH, model_dir=config.PROJECT_ROOT / "models",
      tracking_uri=config.MLFLOW_TRACKING_URI, artifact_dir=config.MLFLOW_ARTIFACT_DIR,
      results_path=config.CV_RESULTS_PATH, min_roc_auc=config.MIN_CV_ROC_AUC,
      quick=False) -> dict       # the saved metadata
```

`quick=True` uses one-point grids so tests stay fast. All output paths are arguments, so tests
can write to `tmp_path`. Steps:

1. `load_clean`, then `split`. From here until step 6, do not touch the test split.
2. One `StratifiedKFold(CV_FOLDS, shuffle=True, random_state=RANDOM_SEED)` for everything.
3. For each candidate, `GridSearchCV(scoring=[accuracy, precision, recall, f1, roc_auc],
   refit="roc_auc")`, then out-of-fold probabilities by `cross_val_predict` with the best
   parameters.

   | Candidate, simplest first | Grid |
   |---|---|
   | `baseline` (`DummyClassifier(strategy="prior")`, never selectable) | none |
   | `logreg_raw` (no engineered feature) | `alpha` 0.1, 1, 10, 100; `class_weight` None, balanced |
   | `logreg` | same |
   | `random_forest` | `n_estimators` 300; `max_depth` 3, 5, None; `min_samples_leaf` 1, 3, 5; `max_features` sqrt, 0.5 |

4. If the experiment does not exist, create it with `artifact_location=artifact_dir.as_uri()`.
   Log one MLflow run per candidate: best parameters, mean and standard deviation of each CV
   metric (threshold 0.5), out-of-fold metrics, the full grid results as CSV, out-of-fold ROC and
   confusion matrix plots, and the fitted model.
5. Choose the model by the one-standard-error rule (`std / sqrt(CV_FOLDS)` of the best candidate).
   Choose the threshold from its out-of-fold probabilities. Stop with an error if its CV ROC-AUC
   is below `min_roc_auc`, before writing the bundle.
6. Final run `final-<name>`: refit on the whole training split, score the test split once at the
   threshold, log metrics with the prefix `test_`, plots, threshold and model, and register the
   model as `config.MLFLOW_REGISTERED_MODEL`. Tag it `stage=final`.
7. `save_bundle`, then write `model_comparison.csv`, one row per candidate with the columns
   `model, selected, best_params, cv_roc_auc_mean, cv_roc_auc_std` and the same pair for
   `accuracy, precision, recall, f1`.

The test split has only 61 rows, so one patient changes accuracy by about 1.6 points. Say this
wherever the test score is reported. Out-of-fold results at the chosen threshold are slightly
optimistic because the threshold was chosen on them.

**`eda.py`** provides `make_all_figures(df, out_dir=config.FIGURES_DIR) -> list[Path]` and one
function per figure, which the notebook calls. Required files: `class_balance.png`,
`missing_values.png`, `numeric_histograms.png`, `categorical_disease_rate.png`,
`correlation_heatmap.png`, `hr_vs_age.png` (thalach against age by class, with the 220 - age
line). EDA describes the full cleaned dataset; modelling choices must not be tuned from test rows.

The notebook covers every EDA topic in the FAQ and has a short written finding after each plot,
based on what the output shows.

**`predict.py`** provides `predict_file(input_path, model_dir=config.MODEL_DIR) -> list[dict]`. It
accepts a JSON object or a list of objects, uses `load_bundle`, validates input against the schema
with a clear error, and prints JSON.

**A's tests must cover**: hash mismatch rejected (no network in tests; use a `file://` URL), "?"
becomes missing, target binarised, bad values rejected, split stratified and repeatable, the
engineered value, preprocessing learned from training rows only, unseen fold categories, threshold
rule including ties, `train(quick=True)` on synthetic data in `tmp_path` writes a loadable bundle
and logs one run per candidate plus the final one, quality gate failure writes no bundle, and
prediction from a file.

## 7. Developer B: serving and operations

B does not need A's work. Use `stub_model_dir` in tests. To run the API or build the image with
the stand-in model:

```powershell
python -m tests.stub_model                      # writes build/stub-model/
$env:MODEL_DIR = "build/stub-model"
python -m uvicorn heart_disease.api.main:app --port 8000
Remove-Item Env:MODEL_DIR                       # back to the real model
```

**`main.py`** provides `create_app(model_dir: Path | None = None) -> FastAPI` and `app =
create_app()`. `None` means `config.MODEL_DIR`. Load the bundle in the lifespan handler. If it
fails, log the error, stay up and report not ready, so the cause can be read from the logs. Each
app has its own `CollectorRegistry`, so tests can create many apps. Use a plain `def` for
`/predict` (it runs in a thread pool) and protect shared state with a lock. Run one uvicorn worker
per container and scale with replicas, because metrics are held in process memory.

| Endpoint | Success | Failure |
|---|---|---|
| `GET /` | 200, service name, version, links, disclaimer | |
| `GET /health` (liveness) | 200 `{"status": "ok"}` | |
| `GET /ready` (readiness) | 200 `{"status": "ready", "model_name": "...", "model_version": "..."}` | 503 `{"detail": "model not loaded"}` |
| `POST /predict` | 200, below | 422 invalid input, 503 model not loaded |
| `GET /metrics` | 200, Prometheus text | |

`/docs` is the FastAPI Swagger page. Request (`ca` and `thal` may be null or omitted):

```json
{"age": 57, "sex": 1, "cp": 4, "trestbps": 140, "chol": 241, "fbs": 0, "restecg": 0,
 "thalach": 123, "exang": 1, "oldpeak": 0.2, "slope": 2, "ca": 0, "thal": 7}
```

Response (illustrative values):

```json
{
  "prediction": 1,
  "label": "disease",
  "confidence": 0.71,
  "probability": 0.71,
  "threshold": 0.4,
  "model_version": "1.0.0-abcd1234",
  "request_id": "5d0c...",
  "warnings": ["chol=600 is outside the training range 126 to 564"]
}
```

`probability` and `confidence` are returned unrounded. `warnings` is an empty list when nothing
is unusual.

**`schemas.py`**: a hand-written Pydantic model `PatientFeatures` with
`extra="forbid"` and `allow_inf_nan=False`. Use `Field(ge=, le=)` for numeric features, `int` for
`ca`, and `Literal[...]` for codes. A test must compare every field with `config.FEATURES`, so the
two cannot drift apart. Also `PredictionResponse`. Set `protected_namespaces=()` on models with
`model_` fields if Pydantic warns.

**`logging_config.py`**: one JSON object per line on stdout. Request log fields: `timestamp`,
`level`, `event` (`"request"`), `request_id`, `method`, `path`, `status`, `duration_ms`, and for
predictions `prediction`, `probability`, `model_version`. Never log feature values, including in
validation errors. Default FastAPI 422 responses echo the input to the caller, which is fine, but
the log must hold only the field names. Accept `X-Request-ID` if it matches
`[A-Za-z0-9-]{1,64}`, otherwise generate a UUID; return it in the same header. Turn off uvicorn's
access log to avoid duplicates.

**`monitoring.py`**: Prometheus metrics.

| Metric | Type | Labels |
|---|---|---|
| `heart_api_requests_total` | counter | `method`, `endpoint`, `status` |
| `heart_api_request_duration_seconds` | histogram | `endpoint` |
| `heart_predictions_total` | counter | `outcome` (`disease`, `no_disease`) |
| `heart_prediction_probability` | histogram, buckets 0.1 to 1.0 | |
| `heart_input_out_of_range_total` | counter | `feature` |
| `heart_input_drift_score` | gauge | `feature` |
| `heart_model_loaded` | gauge, 0 or 1 | |
| `heart_model_info` | gauge, always 1 | `model_name`, `model_version` |

- `endpoint` is the route template (`request.scope["route"].path`), or `unmatched`. Using the raw
  path would let callers create unlimited series.
- Drift score = (mean of the last `DRIFT_WINDOW` values - training mean) / training std, for each
  numeric feature, skipping nulls. Publish it only after 30 values. With 100 values the score
  moves by about 0.1 through chance alone, so an absolute score above 0.5 is a real shift. A
  training std of 0 gives no score. Each pod keeps its own window.

**Dockerfile**: base `python:3.13.5-slim-bookworm`; install `requirements-serve.txt` first
(cached layer); copy `src/` and the model; `ENV PYTHONPATH=/app/src PYTHONUNBUFFERED=1
MODEL_DIR=/app/models`; numeric non-root user `USER 10001`; `EXPOSE 8000`; `HEALTHCHECK` with
Python's `urllib` on `/health` (slim images have no curl); exec-form `CMD`. Build argument
`ARG MODEL_SOURCE=models`, then `COPY ${MODEL_SOURCE}/ /app/models/`. See section 8 for the
certificate step. `.dockerignore` is an allow-list: tell the Lead if you need another path.

**docker-compose.yml**: services `api`, `prometheus` (`prom/prometheus:v3.17.0`), `grafana`
(`grafana/grafana:13.4.1`). Publish ports on `127.0.0.1`. Provision the data source and the
dashboard. Dashboard panels: request rate by status, p50 and p95 latency, error rate, predictions
by outcome, share predicted as disease, probability distribution, drift score by feature,
out-of-range inputs, model version. Alert rules: `HeartApiDown`, `HeartApiHighErrorRate` (5xx above
5% for 5 minutes), `HeartInputDrift` (absolute score above 0.5 for 10 minutes).

**k8s/**: everything named `heart-disease-api`, label `app: heart-disease-api`, default namespace.
Deployment: 2 replicas, `imagePullPolicy: IfNotPresent` (local image), startup and liveness probes
on `/health`, readiness on `/ready`, requests 100m CPU and 256Mi, limits 500m and 512Mi,
`runAsNonRoot`, no privilege escalation, all capabilities dropped, read-only root filesystem with
an `emptyDir` at `/tmp`, `automountServiceAccountToken: false`, Prometheus scrape annotations.
Service: `LoadBalancer`, port 8080 to 8000. The Ingress is optional, needs a controller, and is not
part of the main path.

**scripts/** (standard library only; exit 1 on any failure):

- `smoke_test.py --url http://localhost:8000 [--timeout 60] [--allow-stub]`: waits for `/ready`;
  posts both samples; checks status, keys, ranges and that `prediction == (probability >=
  threshold)`; checks that an invalid patient gives 422; checks that `/metrics` contains
  `heart_predictions_total`. Fails for a `stub-` model version unless `--allow-stub` is given.
- `send_traffic.py --url ... --count 200 [--shift]`: sends synthetic valid patients and some
  invalid ones so the dashboard has data. `--shift` moves age and cholesterol upwards to show
  drift. Seeded.

Do not assert which class the samples receive; that depends on the final model.

**ci.yml** (`actions/checkout@v7`, `setup-python@v7`, `upload-artifact@v7`,
`download-artifact@v8`; these tags exist): on push, pull request and manual start; `permissions: contents: read`; jobs in
order `lint` (`ruff check .`, `ruff format --check .`), `test` (pytest with coverage), `train`,
`docker`, each with `needs:` the previous one. `train` uses the committed CSV, so CI does not depend
on the UCI site, and prints the comparison table to the job summary. `docker` downloads the model
artifact from `train`, builds the image, runs it, checks the user is not root, runs
`smoke_test.py`, and prints container logs even on failure. Upload the test and coverage report,
the model with its metadata, the MLflow store, figures, and container logs. Do not use
`continue-on-error` or `|| true` on a check.

**B's tests must cover**: valid prediction and all response keys, threshold agreement, nulls and
omitted `ca`/`thal`, out-of-range, wrong code, missing and extra fields give 422, not-ready gives 503
while `/health` stays 200, request ID returned and unsafe ones replaced, logs contain no feature
values, metrics change after a request, drift score before and after 30 values, unmatched paths
do not create series, the schema matches `config.FEATURES`. `test_deploy_files.py` parses the YAML
and JSON files and checks that ports, image name, probes and dashboard metric names agree with
this document (`pyyaml` is already installed).

## 8. Certificates inside `docker build`

Avast re-signs HTTPS on this machine, and a container does not trust its certificate, so
`pip install` during the build can fail with a certificate error. The Dockerfile supports an optional extra certificate file, passed as
a build secret so it never ends up in the image:

```dockerfile
# syntax=docker/dockerfile:1
RUN --mount=type=secret,id=extra_ca,required=false \
    if [ -f /run/secrets/extra_ca ]; then export PIP_CERT=/run/secrets/extra_ca; fi; \
    pip install --no-cache-dir -r requirements-serve.txt
```

CI and other machines build normally, without the secret. On this machine, export the root
certificate (public, not a private key) into the git-ignored `certs/` folder:

```powershell
New-Item -ItemType Directory -Force certs | Out-Null
$c = Get-ChildItem Cert:\LocalMachine\Root | Where-Object Subject -like "*Avast Web/Mail Shield Root*" | Select-Object -First 1
if (-not $c) { throw "Avast root certificate not found" }
$b64 = [Convert]::ToBase64String($c.RawData, "InsertLineBreaks")
"-----BEGIN CERTIFICATE-----`n$b64`n-----END CERTIFICATE-----" | Set-Content -Encoding ascii certs\extra_ca.pem
```

The build works on this machine with the secret. Avast also re-signs the connection to the local
Kubernetes API, so `kubectl` on Windows fails with an x509 error. Do not pass
`--insecure-skip-tls-verify`. `scripts/kubectl.ps1` runs the same commands from a container, where
the cluster's own certificate is seen and checked.

## 9. What to finish before Docker is available

Both developers finish everything here first. None of it needs Docker or a cluster.

```powershell
python -m ruff check .
python -m ruff format --check .
python -m pytest --cov
# A
python -m heart_disease.data
python -m heart_disease.eda
python -m heart_disease.train
python -m nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb
# B, in two terminals, with MODEL_DIR=build/stub-model
python -m uvicorn heart_disease.api.main:app --port 8000
python scripts/smoke_test.py --url http://localhost:8000 --allow-stub
```

When both are done, Integration runs A's `predict.py` on `samples/*.json` and B's smoke test
against the real model, without `--allow-stub`.

## 10. Post-restart checklist (needs Docker or Kubernetes)

Run in order from the repository root in PowerShell with `.venv` active. Stop at the first failure.
Save each screenshot under the given name in `screenshots/`.

1. **User:** restart Windows, start Docker Desktop, wait until it says it is running.
   ```powershell
   docker version          # must show a Server section
   ```
2. **User:** Docker Desktop, Settings, Kubernetes, Enable Kubernetes, Apply. Wait for green.
   If it offers a choice of provisioner, pick **kubeadm**: it can use locally built images. With
   **kind**, local images are visible only if Settings, General, "Use containerd for pulling and
   storing images" is on.
   Screenshot `k8s_enabled.png`. This can run while steps 3 to 5 proceed.
3. **Build.** Run the section 8 export first, then:
   ```powershell
   docker build --secret id=extra_ca,src=certs/extra_ca.pem -t heart-disease-api:1.0.0 .
   docker image ls heart-disease-api
   ```
   On a machine without TLS interception, omit `--secret ...`. Screenshot `docker_build.png`.
4. **Run and test the container.**
   ```powershell
   docker run -d --name heart-api -p 127.0.0.1:8000:8000 heart-disease-api:1.0.0
   python scripts/smoke_test.py --url http://localhost:8000
   docker exec heart-api id -u        # must print 10001
   docker logs heart-api --tail 20    # JSON lines, no patient values
   docker rm -f heart-api
   ```
   Screenshots `docker_smoke_test.png` and `swagger_ui.png` (http://localhost:8000/docs).
5. **Monitoring stack.**
   ```powershell
   docker compose config --quiet
   docker compose up -d --no-build
   python scripts/smoke_test.py --url http://localhost:8000
   python scripts/send_traffic.py --url http://localhost:8000 --count 200
   python scripts/send_traffic.py --url http://localhost:8000 --count 200 --shift
   ```
   Check http://localhost:9090/targets (API target is UP) and http://localhost:3000 (all panels
   have data). Screenshots `prometheus_targets.png`, `grafana_dashboard.png`,
   `grafana_drift.png`. The drift alert must hold for 10 minutes before it fires, so right after the
   traffic scripts it is only "pending". Prometheus here watches the compose API, not the
   Kubernetes pods. Then `docker compose down`.
6. **Kubernetes.** If `kubectl` reports an x509 error, use `.\scripts\kubectl.ps1` (section 8).
   ```powershell
   kubectl config use-context docker-desktop
   kubectl get nodes
   kubectl apply --dry-run=server -f k8s/deployment.yaml -f k8s/service.yaml
   kubectl apply -f k8s/deployment.yaml -f k8s/service.yaml
   kubectl rollout status deployment/heart-disease-api --timeout=180s
   kubectl get deployment,pods,service -o wide
   python scripts/smoke_test.py --url http://localhost:8080
   kubectl logs -l app=heart-disease-api --tail=10
   ```
   The service's EXTERNAL-IP should be `localhost`. If pods show `ErrImageNeverPull` or
   `ImagePullBackOff`, the cluster cannot see the local image: check the provisioner in step 2. Screenshots
   `k8s_resources.png`, `k8s_smoke_test.png`.
7. **Self-healing demonstration (optional, good for the video).** Delete one pod with
   `kubectl delete pod <name>`, then show the replacement and a working `/predict`.
8. **Clean up** after recording: `kubectl delete -f k8s/service.yaml -f k8s/deployment.yaml`.

Not dependent on Docker, but still needing the user: create the GitHub repository and push, take
CI screenshots (`ci_success.png`, `ci_artifacts.png`), take MLflow screenshots (`mlflow_runs.png`,
`mlflow_final_run.png`), and record the video.

## 11. Requirement map

| Requirement (brief or FAQ) | Marks | Satisfied by | Owner |
|---|---|---|---|
| Download script, UCI Heart Disease dataset | 5 (task 1) | `data.py` | A |
| Cleaned dataset committed | | `data/processed/heart_cleveland_clean.csv` | A |
| Missing values handled, features encoded and scaled | | `data.py`, `features.py` | A |
| Histograms, heatmap, class balance, missing values, relationships | | `eda.py`, `notebooks/01_eda.ipynb`, `reports/figures/` | A |
| Correct train/test split | 8 (task 2) | `data.py: split` | A |
| At least two models, tuned | | `train.py` | A |
| Cross-validation, accuracy, precision, recall, F1, ROC-AUC | | `evaluate.py`, `train.py`, `reports/model_comparison.csv` | A |
| Selection and tuning documented | | section 2, report | Lead, Integration |
| MLflow parameters, metrics, plots, artifacts, models, versions | 5 (task 3) | `train.py` | A |
| Final model in a reusable format | 7 (task 4) | `models/`, `bundle.py` | A, Lead |
| Pinned requirements | | `requirements*.txt`, `constraints.txt` | Lead |
| Reusable preprocessing Pipeline and ColumnTransformer | | `features.py` | A |
| Inference script | | `predict.py` | A |
| Unit tests for data and model code | 8 (task 5) | `tests/` (the brief's "test/ folder") | A, Lead |
| API tests | | `tests/test_api.py`, `tests/test_monitoring.py` | B |
| CI: lint, test, train, build; artifacts; fails on errors, clear logs | | `.github/workflows/ci.yml`, `pyproject.toml` | B, Lead |
| Dockerfile; `/predict` with JSON in, prediction and confidence out | 5 (task 6) | `Dockerfile`, `src/heart_disease/api/` | B |
| Container built and tested with sample input | | `scripts/smoke_test.py`, `samples/`, CI, section 10 steps 3 and 4 | B, Integration |
| Kubernetes Deployment and Service, load balancer | 7 (task 7) | `k8s/` | B |
| Endpoints verified, deployment screenshots | | section 10 step 6, `screenshots/` | Integration |
| Request logging | 3 (task 8) | `logging_config.py` | B |
| Prometheus and Grafana, response and drift monitoring | | `monitoring.py`, `monitoring/`, `docker-compose.yml` | B |
| Report of 10 pages: overview, setup, EDA, model comparison, MLflow, architecture, CI and deployment screenshots, repository link | 2 (task 9) | `docs/report/`, `README.md` | Integration |
| API URL or local access instructions | | `README.md` | Integration |
| GitHub repository, clean and organised | | whole tree | User |
| Short video of the pipeline | | recorded after section 10 | User |
| Runs from a clean setup | | section 4, CI | all |
| Personalised, own understanding | | section 2; the student must be able to explain each choice | User |

## 12. Definition of done for A and B

- Lint, format check and your tests pass, and your section 9 commands ran successfully.
- Every number you report comes from a command you ran. Name anything not run.
- Report: files created, commands and outcomes, deviations from this contract, open problems.
- Do not run git commands, change Docker or system settings, or put personal names or emails in files.
