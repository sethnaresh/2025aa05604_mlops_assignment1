import sys
from types import SimpleNamespace

import mlflow
import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from heart_disease import config
from heart_disease.bundle import load_bundle
from heart_disease.data import load_clean, split
from heart_disease.evaluate import choose_threshold, compute_metrics
from heart_disease.train import METRICS, Result, TrainingError, main, select, train
from tests.stub_model import synthetic_patients


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    """One quick training run, shared because creating the MLflow database is slow."""
    # The space is deliberate: the real project folder has one too.
    root = tmp_path_factory.mktemp("quick train")
    data_path = root / "clean.csv"
    synthetic_patients().to_csv(data_path, index=False)
    arguments = {
        "data_path": data_path,
        "tracking_uri": f"sqlite:///{(root / 'mlflow.db').as_posix()}",
        "artifact_dir": root / "artifacts",
        "results_path": root / "comparison.csv",
        "min_roc_auc": 0.6,
        "quick": True,
    }
    previous_uri = mlflow.get_tracking_uri()
    metadata = train(model_dir=root / "models", **arguments)
    runs = mlflow.search_runs(experiment_names=[config.MLFLOW_EXPERIMENT])
    yield SimpleNamespace(root=root, arguments=arguments, metadata=metadata, runs=runs)
    mlflow.set_tracking_uri(previous_uri)


def test_bundle_loads_and_predicts(trained, patient):
    bundle = load_bundle(trained.root / "models")
    assert bundle.metadata == trained.metadata
    assert 0 <= bundle.predict([patient])[0].probability <= 1


def test_metadata_is_complete(trained):
    metadata = trained.metadata
    assert {"best_params", "data_sha256", "mlflow_run_id", "trained_at", "versions"} <= set(
        metadata
    )
    assert (metadata["n_train"], metadata["n_test"]) == (160, 40)
    assert set(metadata["cv_metrics"]) == {*METRICS, "roc_auc_std"}
    assert set(metadata["test_metrics"]) == set(METRICS)
    assert metadata["oof_metrics_at_threshold"]["recall"] >= config.TARGET_RECALL


def test_training_stats_come_from_the_training_split(trained):
    X_train, X_test, _, _ = split(synthetic_patients())
    chol = trained.metadata["training_stats"]["chol"]
    assert chol["mean"] == pytest.approx(X_train["chol"].mean())
    assert chol["max"] == pytest.approx(X_train["chol"].max())
    assert list(trained.metadata["training_stats"]) == config.NUMERIC_FEATURES


def test_one_run_per_candidate_plus_the_final_one(trained):
    names = sorted(trained.runs["tags.mlflow.runName"])
    final = f"final-{trained.metadata['model_name']}"
    assert names == sorted(["baseline", "logreg_raw", "logreg", "random_forest", final])
    # Personal account names must not end up in shared tracking data.
    assert set(trained.runs["tags.mlflow.user"]) == {"student"}


def test_only_the_final_run_has_test_metrics(trained):
    scored = trained.runs[trained.runs["metrics.test_roc_auc"].notna()]
    assert scored["tags.stage"].tolist() == ["final"]


def test_fixed_settings_are_logged_next_to_the_tuned_ones(trained):
    runs = trained.runs.set_index("tags.mlflow.runName")
    forest = runs.loc["random_forest"]
    assert forest["params.fixed__n_estimators"] == "20"  # the quick setting
    assert forest["params.fixed__random_state"] == str(config.RANDOM_SEED)
    assert forest["params.model__max_depth"] == "3"
    assert "params.fixed__max_depth" not in runs  # tuned, so not listed as fixed too
    for name in ("logreg_raw", "logreg"):
        assert runs.loc[name, "params.fixed__max_iter"] == "1000"
        assert runs.loc[name, "params.model__alpha"] == "1.0"
    assert runs.loc["baseline", "params.fixed__strategy"] == "prior"
    # The final run describes the same model as the chosen candidate's run.
    chosen = trained.metadata["model_name"]
    settings = [c for c in runs if c.startswith(("params.fixed__", "params.model__"))]
    pd.testing.assert_series_equal(
        runs.loc[f"final-{chosen}", settings], runs.loc[chosen, settings], check_names=False
    )


def test_test_metrics_come_from_the_test_split(trained):
    bundle = load_bundle(trained.root / "models")
    X_train, X_test, y_train, y_test = split(load_clean(trained.arguments["data_path"]))

    def score(X, y):
        return compute_metrics(y, bundle.pipeline.predict_proba(X)[:, 1], bundle.threshold)

    expected = score(X_test, y_test)
    assert expected != score(X_train, y_train)  # otherwise this test could not tell them apart
    assert trained.metadata["test_metrics"] == pytest.approx(expected)
    final = trained.runs[trained.runs["tags.stage"] == "final"].iloc[0]
    assert {name: final[f"metrics.test_{name}"] for name in METRICS} == pytest.approx(expected)


def test_threshold_and_oof_metrics_use_out_of_fold_probabilities(trained):
    X_train, _, y_train, _ = split(load_clean(trained.arguments["data_path"]))
    pipeline = load_bundle(trained.root / "models").pipeline
    folds = StratifiedKFold(config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_SEED)
    # cross_val_predict fits fresh copies, so no row is scored by a model that saw it.
    proba = cross_val_predict(pipeline, X_train, y_train, cv=folds, method="predict_proba")[:, 1]
    threshold = choose_threshold(y_train, proba)
    assert trained.metadata["threshold"] == pytest.approx(threshold)
    expected = compute_metrics(y_train, proba, threshold)
    assert trained.metadata["oof_metrics_at_threshold"] == pytest.approx(expected)


def test_runs_have_plots_grid_results_and_a_loadable_model(trained):
    client = mlflow.MlflowClient()
    for run_id, stage in zip(trained.runs["run_id"], trained.runs["tags.stage"], strict=True):
        assert len(client.list_artifacts(run_id, "plots")) == 2
        if stage == "candidate":
            files = [item.path for item in client.list_artifacts(run_id)]
            assert "grid_results.csv" in files
    registered = mlflow.sklearn.load_model(f"models:/{config.MLFLOW_REGISTERED_MODEL}/1")
    X = synthetic_patients()[config.FEATURE_NAMES]
    served = load_bundle(trained.root / "models").pipeline
    np.testing.assert_array_equal(registered.predict_proba(X), served.predict_proba(X))


def test_comparison_table(trained):
    table = pd.read_csv(trained.root / "comparison.csv")
    assert table["model"].tolist() == ["baseline", "logreg_raw", "logreg", "random_forest"]
    assert table.loc[table["selected"], "model"].tolist() == [trained.metadata["model_name"]]


def test_quality_gate_writes_no_bundle(trained, tmp_path):
    arguments = {**trained.arguments, "min_roc_auc": 1.01, "results_path": tmp_path / "x.csv"}
    with pytest.raises(TrainingError, match="below the minimum"):
        train(model_dir=tmp_path / "models", **arguments)
    assert not (tmp_path / "models").exists()


def test_command_line_fails_when_the_quality_gate_fails(monkeypatch, capsys):
    def failing_train():
        raise TrainingError("below the minimum")

    monkeypatch.setattr("heart_disease.train.train", failing_train)
    monkeypatch.setattr(sys, "argv", ["train"])
    assert main() != 0  # CI relies on this to stop on a bad model
    assert "below the minimum" in capsys.readouterr().err


def make_result(name, roc_auc, std=0.02):
    cv = {"roc_auc": roc_auc, "roc_auc_std": std}
    return Result(name, None, {}, cv, np.array([]), pd.DataFrame(), 0.0)


def test_simpler_model_wins_within_one_standard_error():
    # The standard error is 0.02 / sqrt(5) = 0.0089.
    results = [make_result("simple", 0.895), make_result("complex", 0.900)]
    assert select(results).name == "simple"


def test_complex_model_wins_when_clearly_better():
    results = [make_result("simple", 0.880), make_result("complex", 0.900)]
    assert select(results).name == "complex"


def test_baseline_is_never_selected():
    results = [make_result("baseline", 0.99), make_result("simple", 0.6)]
    assert select(results).name == "simple"
