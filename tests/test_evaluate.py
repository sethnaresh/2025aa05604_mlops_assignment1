import pytest

from heart_disease.evaluate import choose_threshold, compute_metrics, plot_confusion, plot_roc

Y = [0, 0, 1, 1]
PROBA = [0.1, 0.6, 0.4, 0.9]


def test_metrics_by_hand():
    # At 0.5 the second and fourth are positive: one false alarm, one hit, one miss.
    metrics = compute_metrics(Y, PROBA, 0.5)
    # ROC-AUC: 3 of the 4 (sick, healthy) pairs are ranked the right way round.
    expected = {"accuracy": 0.5, "precision": 0.5, "recall": 0.5, "f1": 0.5, "roc_auc": 0.75}
    assert metrics == pytest.approx(expected)
    assert all(type(value) is float for value in metrics.values())  # JSON needs plain floats


def test_probability_equal_to_the_threshold_counts_as_positive():
    assert compute_metrics(Y, PROBA, 0.4)["recall"] == 1.0


def test_precision_is_zero_when_nothing_is_flagged():
    assert compute_metrics(Y, PROBA, 0.95)["precision"] == 0.0


def test_threshold_is_the_highest_that_reaches_the_recall():
    y = [1, 1, 1, 1, 0]
    proba = [0.9, 0.7, 0.5, 0.2, 0.6]
    assert choose_threshold(y, proba, target_recall=0.75) == 0.5
    assert choose_threshold(y, proba, target_recall=0.76) == 0.2


def test_threshold_with_tied_probabilities():
    # The three patients at 0.5 can only be flagged together.
    assert choose_threshold([1, 1, 1, 0, 1], [0.9, 0.5, 0.5, 0.5, 0.1], 0.5) == 0.5


def test_threshold_is_not_rounded():
    value = 0.123456789012345
    assert choose_threshold([1, 0], [value, 0.05], 0.9) == value


def test_threshold_needs_a_positive_case():
    with pytest.raises(ValueError, match="positive"):
        choose_threshold([0, 0], [0.2, 0.3])


def test_plots_are_written(tmp_path):
    roc = plot_roc(Y, PROBA, "ROC", tmp_path / "new" / "roc.png")
    confusion = plot_confusion(Y, PROBA, 0.5, "Confusion", tmp_path / "confusion.png")
    assert roc.stat().st_size > 0
    assert confusion.stat().st_size > 0
