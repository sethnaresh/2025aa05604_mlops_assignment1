import pytest

from heart_disease import config
from heart_disease.eda import correlations, disease_rates, make_all_figures


def test_all_required_figures_are_written(synthetic_data, tmp_path):
    synthetic_data.loc[0, ["ca", "thal"]] = None
    paths = make_all_figures(synthetic_data, tmp_path / "figures")
    assert {path.name for path in paths} == {
        "class_balance.png",
        "missing_values.png",
        "numeric_histograms.png",
        "categorical_disease_rate.png",
        "correlation_heatmap.png",
        "hr_vs_age.png",
    }
    assert all(path.stat().st_size > 0 for path in paths)


def test_disease_rates(synthetic_data):
    rates = disease_rates(synthetic_data, "sex")
    men = synthetic_data[synthetic_data["sex"] == 1]
    assert rates.loc[1, "rate"] == pytest.approx(men[config.TARGET].mean())
    assert rates["patients"].sum() == len(synthetic_data)


def test_correlations_leave_out_unordered_codes(synthetic_data):
    assert set(correlations(synthetic_data)).isdisjoint(config.CATEGORICAL_FEATURES)
