"""Shared paths, constants and feature schema.

This is the single source of truth for training and serving. It uses the standard
library only, so every other module can import it cheaply.
"""

import os
from dataclasses import dataclass
from pathlib import Path

# --- Paths -------------------------------------------------------------------
# In the repository this is the repo root; in the container it is /app.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "processed.cleveland.data"
CLEAN_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "heart_cleveland_clean.csv"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
CV_RESULTS_PATH = PROJECT_ROOT / "reports" / "model_comparison.csv"

# MODEL_DIR can be overridden, for example to serve the stub model.
MODEL_DIR = Path(os.getenv("MODEL_DIR", str(PROJECT_ROOT / "models")))
MODEL_FILENAME = "model.joblib"
METADATA_FILENAME = "metadata.json"

# --- Dataset -----------------------------------------------------------------
DATA_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/"
    "heart-disease/processed.cleveland.data"
)
RAW_DATA_SHA256 = "a74b7efa387bc9d108d7d0115d831fe9b414b29ae7124f331b622b4efa0427c8"
MISSING_MARKER = "?"
RAW_TARGET = "num"  # 0 = no disease, 1-4 = increasing severity
TARGET = "target"  # 0 = no disease, 1 = disease (num > 0)

# --- Experiment --------------------------------------------------------------
RANDOM_SEED = 42
TEST_SIZE = 0.20
CV_FOLDS = 5
TARGET_RECALL = 0.90  # recall the operating threshold must reach out-of-fold
MIN_CV_ROC_AUC = 0.80  # training fails below this (quality gate used by CI)

MLFLOW_EXPERIMENT = "heart-disease-cleveland"
MLFLOW_REGISTERED_MODEL = "heart-disease-classifier"
MLFLOW_ARTIFACT_DIR = PROJECT_ROOT / "mlartifacts"
MLFLOW_TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI", f"sqlite:///{(PROJECT_ROOT / 'mlflow.db').as_posix()}"
)

MODEL_RELEASE = "1.0.0"


# --- Feature schema ----------------------------------------------------------
@dataclass(frozen=True)
class Feature:
    """One model input.

    Numeric features have an inclusive [low, high] range of plausible values, wider than
    the training data. Categorical and binary features list their allowed codes.
    """

    name: str
    kind: str  # "numeric", "categorical" or "binary"
    description: str
    low: float | None = None
    high: float | None = None
    categories: tuple[int, ...] = ()
    nullable: bool = False  # True where the source data has missing values


# Order matters: it is the column order of the cleaned CSV and of the model input.
FEATURES: tuple[Feature, ...] = (
    Feature("age", "numeric", "Age in years", 18, 100),
    Feature("sex", "binary", "0 = female, 1 = male", categories=(0, 1)),
    Feature(
        "cp",
        "categorical",
        "Chest pain: 1 = typical angina, 2 = atypical angina, 3 = non-anginal, 4 = asymptomatic",
        categories=(1, 2, 3, 4),
    ),
    Feature("trestbps", "numeric", "Resting blood pressure (mm Hg)", 70, 250),
    Feature("chol", "numeric", "Serum cholesterol (mg/dl)", 80, 700),
    Feature("fbs", "binary", "Fasting blood sugar > 120 mg/dl: 0 = no, 1 = yes", categories=(0, 1)),
    Feature(
        "restecg",
        "categorical",
        "Resting ECG: 0 = normal, 1 = ST-T abnormality, 2 = left ventricular hypertrophy",
        categories=(0, 1, 2),
    ),
    Feature("thalach", "numeric", "Maximum heart rate achieved (bpm)", 50, 230),
    Feature("exang", "binary", "Exercise-induced angina: 0 = no, 1 = yes", categories=(0, 1)),
    Feature("oldpeak", "numeric", "ST depression induced by exercise", 0, 10),
    Feature(
        "slope",
        "categorical",
        "Slope of peak exercise ST segment: 1 = up, 2 = flat, 3 = down",
        categories=(1, 2, 3),
    ),
    Feature("ca", "numeric", "Major vessels coloured by fluoroscopy (0-3)", 0, 3, nullable=True),
    Feature(
        "thal",
        "categorical",
        "Thallium scan: 3 = normal, 6 = fixed defect, 7 = reversible defect",
        categories=(3, 6, 7),
        nullable=True,
    ),
)

FEATURE_NAMES: list[str] = [f.name for f in FEATURES]
NUMERIC_FEATURES: list[str] = [f.name for f in FEATURES if f.kind == "numeric"]
CATEGORICAL_FEATURES: list[str] = [f.name for f in FEATURES if f.kind == "categorical"]
BINARY_FEATURES: list[str] = [f.name for f in FEATURES if f.kind == "binary"]
RAW_COLUMNS: list[str] = [*FEATURE_NAMES, RAW_TARGET]

# Derived inside the model pipeline, never supplied by a caller.
ENGINEERED_FEATURE = "hr_pct_predicted"  # thalach / (220 - age)

LABELS = {0: "no_disease", 1: "disease"}
