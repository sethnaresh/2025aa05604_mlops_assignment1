"""Tune the candidate models, choose one, test it once and package it.

    python -m heart_disease.train

Every candidate is one MLflow run. The test split is used only at the very end, for the
chosen model, so it plays no part in tuning, model choice or the threshold.
"""

import argparse
import json
import os
import platform
import sys
import tempfile
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import pandas as pd
import sklearn
from mlflow.models import infer_signature
from mlflow.utils.mlflow_tags import MLFLOW_USER
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import make_scorer, precision_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline

from heart_disease import config
from heart_disease.bundle import save_bundle
from heart_disease.data import file_sha256, load_clean, split
from heart_disease.evaluate import choose_threshold, compute_metrics, plot_confusion, plot_roc
from heart_disease.features import build_pipeline

METRICS = ["accuracy", "precision", "recall", "f1", "roc_auc"]
SCORING = {
    **{name: name for name in METRICS},
    # The baseline never predicts disease, so its precision is 0/0. Count that as 0.
    "precision": make_scorer(precision_score, zero_division=0),
}
BASELINE = "baseline"
# MLflow records the operating system login by default. Keep personal names out.
USER_TAG = {MLFLOW_USER: "student"}
DEFAULT_THRESHOLD = 0.5  # used to compare candidates before a threshold is chosen
N_JOBS = max(1, (os.cpu_count() or 2) // 2)


class TrainingError(RuntimeError):
    """Training finished but the model is not good enough to package."""


@dataclass
class Candidate:
    name: str
    pipeline: Pipeline
    grid: dict[str, list] = field(default_factory=dict)


@dataclass
class Result:
    """What tuning found for one candidate, using the training split only."""

    name: str
    pipeline: Pipeline  # best parameters, refitted on the whole training split
    best_params: dict[str, Any]
    cv: dict[str, float]  # mean over folds, plus "<metric>_std"
    oof_proba: np.ndarray  # each row scored by a model that did not see it
    grid_results: pd.DataFrame
    seconds: float


def build_candidates(quick: bool = False) -> list[Candidate]:
    """The models to compare, simplest first. That order decides near-ties."""
    if quick:
        logreg_grid = {"model__alpha": [1.0]}
        forest_grid = {"model__max_depth": [3]}
    else:
        # alpha is the strength of the penalty that keeps coefficients small.
        logreg_grid = {
            "model__alpha": [0.1, 1.0, 10.0, 100.0],
            "model__class_weight": [None, "balanced"],
        }
        forest_grid = {
            "model__max_depth": [3, 5, None],
            "model__min_samples_leaf": [1, 3, 5],
            "model__max_features": ["sqrt", 0.5],
        }
    logreg = LogisticRegression(max_iter=1000)
    forest = RandomForestClassifier(
        n_estimators=20 if quick else 300, random_state=config.RANDOM_SEED
    )
    return [
        Candidate(BASELINE, build_pipeline(DummyClassifier(strategy="prior"))),
        Candidate("logreg_raw", build_pipeline(logreg, use_engineered=False), logreg_grid),
        Candidate("logreg", build_pipeline(logreg), logreg_grid),
        Candidate("random_forest", build_pipeline(forest), forest_grid),
    ]


def tune(candidate: Candidate, X: pd.DataFrame, y: pd.Series, n_jobs: int = N_JOBS) -> Result:
    """Grid search with cross-validation, then out-of-fold probabilities for the best model."""
    started = time.perf_counter()
    # The same folds for every candidate, so score differences come from the models.
    folds = StratifiedKFold(config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_SEED)
    search = GridSearchCV(
        candidate.pipeline,
        candidate.grid,
        scoring=SCORING,
        refit="roc_auc",
        cv=folds,
        n_jobs=n_jobs,
        error_score="raise",
    )
    search.fit(X, y)
    best = search.best_index_
    cv = {}
    for metric in METRICS:
        cv[metric] = float(search.cv_results_[f"mean_test_{metric}"][best])
        cv[f"{metric}_std"] = float(search.cv_results_[f"std_test_{metric}"][best])
    oof = cross_val_predict(
        search.best_estimator_, X, y, cv=folds, method="predict_proba", n_jobs=n_jobs
    )[:, 1]
    return Result(
        name=candidate.name,
        pipeline=search.best_estimator_,
        best_params=search.best_params_,
        cv=cv,
        oof_proba=oof,
        grid_results=pd.DataFrame(search.cv_results_),
        seconds=time.perf_counter() - started,
    )


def select(results: list[Result]) -> Result:
    """One-standard-error rule: the simplest model that is about as good as the best one.

    results must be ordered from simplest to most complex. A gap smaller than one standard
    error could come from how the folds were drawn, so it does not justify more complexity.
    """
    eligible = [r for r in results if r.name != BASELINE]
    best = max(eligible, key=lambda r: r.cv["roc_auc"])
    standard_error = best.cv["roc_auc_std"] / np.sqrt(config.CV_FOLDS)
    return next(r for r in eligible if r.cv["roc_auc"] >= best.cv["roc_auc"] - standard_error)


def train(
    data_path: Path = config.CLEAN_DATA_PATH,
    model_dir: Path = config.PROJECT_ROOT / "models",
    tracking_uri: str = config.MLFLOW_TRACKING_URI,
    artifact_dir: Path = config.MLFLOW_ARTIFACT_DIR,
    results_path: Path = config.CV_RESULTS_PATH,
    min_roc_auc: float = config.MIN_CV_ROC_AUC,
    quick: bool = False,
) -> dict[str, Any]:
    """Run the whole experiment and return the metadata saved with the chosen model."""
    X_train, X_test, y_train, y_test = split(load_clean(data_path))
    data_sha256 = file_sha256(data_path)

    mlflow.set_tracking_uri(tracking_uri)
    if mlflow.get_experiment_by_name(config.MLFLOW_EXPERIMENT) is None:
        # as_uri() escapes spaces, which a plain path in the artifact location would not.
        mlflow.create_experiment(
            config.MLFLOW_EXPERIMENT, artifact_location=Path(artifact_dir).resolve().as_uri()
        )
    mlflow.set_experiment(config.MLFLOW_EXPERIMENT)

    results = []
    for candidate in build_candidates(quick):
        # Starting worker processes costs more than a quick run saves.
        result = tune(candidate, X_train, y_train, n_jobs=1 if quick else N_JOBS)
        with _start_run(result.name, "candidate", data_sha256):
            _log_candidate(result, X_train, y_train)
        print(
            f"{result.name:14} CV ROC-AUC {result.cv['roc_auc']:.4f} "
            f"(std {result.cv['roc_auc_std']:.4f})  {result.seconds:5.1f}s  {result.best_params}"
        )
        results.append(result)

    chosen = select(results)
    if chosen.cv["roc_auc"] < min_roc_auc:
        raise TrainingError(
            f"{chosen.name} has CV ROC-AUC {chosen.cv['roc_auc']:.4f}, below the minimum "
            f"{min_roc_auc}. No model was saved."
        )
    threshold = choose_threshold(y_train, chosen.oof_proba)

    # First and only use of the test split.
    test_proba = chosen.pipeline.predict_proba(X_test)[:, 1]
    test_metrics = compute_metrics(y_test, test_proba, threshold)
    oof_metrics = compute_metrics(y_train, chosen.oof_proba, threshold)

    with _start_run(f"final-{chosen.name}", "final", data_sha256) as run:
        _log_model_params(chosen)
        mlflow.log_param("threshold", threshold)
        mlflow.log_metric("threshold", threshold)
        mlflow.log_metrics({f"test_{name}": value for name, value in test_metrics.items()})
        mlflow.log_metrics({f"oof_{name}": value for name, value in oof_metrics.items()})
        _log_plots(y_test, test_proba, threshold, f"Test split: {chosen.name}", "test")
        _log_model(chosen.pipeline, X_train, registered_name=config.MLFLOW_REGISTERED_MODEL)

        stats = X_train[config.NUMERIC_FEATURES].agg(["mean", "std", "min", "max"])
        metadata = save_bundle(
            chosen.pipeline,
            {
                "release": config.MODEL_RELEASE,
                "model_name": chosen.name,
                "threshold": threshold,
                "feature_names": config.FEATURE_NAMES,
                "training_stats": stats.to_dict(),
                "best_params": chosen.best_params,
                "cv_metrics": {m: chosen.cv[m] for m in [*METRICS, "roc_auc_std"]},
                "oof_metrics_at_threshold": oof_metrics,
                "test_metrics": test_metrics,
                "n_train": len(X_train),
                "n_test": len(X_test),
                "data_sha256": data_sha256,
                "random_seed": config.RANDOM_SEED,
                "mlflow_run_id": run.info.run_id,
                "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
                "versions": {
                    "python": platform.python_version(),
                    "scikit-learn": sklearn.__version__,
                    "pandas": pd.__version__,
                    "numpy": np.__version__,
                },
            },
            Path(model_dir),
        )
        # Links the registered MLflow model to the exact files that are served.
        mlflow.set_tag("model_version", metadata["model_version"])
        mlflow.log_dict(metadata, config.METADATA_FILENAME)

    _write_comparison(results, chosen.name, Path(results_path))
    return metadata


def _start_run(name: str, stage: str, data_sha256: str):
    tags = {"stage": stage, "data_sha256": data_sha256, **USER_TAG}
    run = mlflow.start_run(run_name=name, tags=tags)
    mlflow.log_params({"random_seed": config.RANDOM_SEED, "cv_folds": config.CV_FOLDS})
    return run


def fixed_params(result: Result) -> dict[str, Any]:
    """The model settings that were not tuned, such as the number of trees.

    The "fixed__" prefix keeps them apart from the tuned "model__" ones in MLflow.
    """
    settings = result.pipeline.named_steps["model"].get_params()
    return {
        f"fixed__{name}": value
        for name, value in settings.items()
        # scikit-learn marks settings that are on their way out with this placeholder.
        if f"model__{name}" not in result.best_params and value != "deprecated"
    }


def _log_model_params(result: Result) -> None:
    mlflow.log_params({"model": result.name, **result.best_params, **fixed_params(result)})


def _log_candidate(result: Result, X_train: pd.DataFrame, y_train: pd.Series) -> None:
    _log_model_params(result)
    for metric in METRICS:
        mlflow.log_metric(f"cv_{metric}_mean", result.cv[metric])
        mlflow.log_metric(f"cv_{metric}_std", result.cv[f"{metric}_std"])
    oof_metrics = compute_metrics(y_train, result.oof_proba, DEFAULT_THRESHOLD)
    mlflow.log_metrics({f"oof_{name}": value for name, value in oof_metrics.items()})
    mlflow.log_metric("tuning_seconds", result.seconds)
    mlflow.log_text(result.grid_results.to_csv(index=False), "grid_results.csv")
    title = f"Out-of-fold: {result.name}"
    _log_plots(y_train, result.oof_proba, DEFAULT_THRESHOLD, title, "oof")
    _log_model(result.pipeline, X_train)


def _log_plots(y_true, proba, threshold: float, title: str, prefix: str) -> None:
    with tempfile.TemporaryDirectory() as folder:
        plot_roc(y_true, proba, title, Path(folder) / f"{prefix}_roc.png")
        plot_confusion(y_true, proba, threshold, title, Path(folder) / f"{prefix}_confusion.png")
        mlflow.log_artifacts(folder, "plots")


def _log_model(pipeline: Pipeline, X: pd.DataFrame, registered_name: str | None = None) -> None:
    mlflow.sklearn.log_model(
        pipeline,
        name="model",
        # The default format rejects our own feature function as an untrusted type.
        serialization_format="cloudpickle",
        signature=infer_signature(X, pipeline.predict(X)),
        # The pipeline refers to functions in this package, so ship the package with it.
        code_paths=[str(Path(__file__).parent)],
        # Listed by hand because MLflow's automatic detection reloads the model each time.
        pip_requirements=[
            f"scikit-learn=={sklearn.__version__}",
            f"pandas=={pd.__version__}",
            f"numpy=={np.__version__}",
        ],
        registered_model_name=registered_name,
        tags=USER_TAG,
    )


def _write_comparison(results: list[Result], chosen_name: str, path: Path) -> None:
    rows = []
    for result in results:
        row = {
            "model": result.name,
            "selected": result.name == chosen_name,
            "best_params": json.dumps(result.best_params),
        }
        for metric in ["roc_auc", "accuracy", "precision", "recall", "f1"]:
            row[f"cv_{metric}_mean"] = result.cv[metric]
            row[f"cv_{metric}_std"] = result.cv[f"{metric}_std"]
        rows.append(row)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False, lineterminator="\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="Train, choose, test and package the model.")
    parser.parse_args()
    started = time.perf_counter()
    try:
        metadata = train()
    except (OSError, ValueError, TrainingError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(f"\nchosen: {metadata['model_name']} {metadata['best_params']}")
    print(f"threshold: {metadata['threshold']:.4f}")
    print(f"out-of-fold at threshold: {_format(metadata['oof_metrics_at_threshold'])}")
    print(f"test ({metadata['n_test']} rows):  {_format(metadata['test_metrics'])}")
    print("One test patient changes accuracy by about 1.6 points, so read it as approximate.")
    print(f"saved {metadata['model_version']} in {time.perf_counter() - started:.0f}s")
    return 0


def _format(metrics: dict[str, float]) -> str:
    return "  ".join(f"{name} {value:.3f}" for name, value in metrics.items())


if __name__ == "__main__":
    sys.exit(main())
