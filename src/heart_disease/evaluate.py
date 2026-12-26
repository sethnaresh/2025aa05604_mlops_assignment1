"""Metrics, the operating threshold and evaluation plots."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files; CI and containers have no display

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    ConfusionMatrixDisplay,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from heart_disease import config  # noqa: E402

LINE_COLOR = "#257de0"
REFERENCE_COLOR = "#666666"


def compute_metrics(y_true, proba, threshold: float) -> dict[str, float]:
    """Classification metrics at the threshold. ROC-AUC does not depend on the threshold."""
    predicted = (np.asarray(proba) >= threshold).astype(int)
    # zero_division=0: the baseline never predicts disease, so its precision is 0/0.
    return {
        "accuracy": float(accuracy_score(y_true, predicted)),
        "precision": float(precision_score(y_true, predicted, zero_division=0)),
        "recall": float(recall_score(y_true, predicted, zero_division=0)),
        "f1": float(f1_score(y_true, predicted, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, proba)),
    }


def choose_threshold(y_true, proba, target_recall: float = config.TARGET_RECALL) -> float:
    """Return the highest observed probability that still reaches the target recall.

    Lowering the threshold finds more patients but raises more false alarms, so we stop
    at the first value that finds enough. The result is not rounded: rounding up could
    drop the very patient that made the recall sufficient.
    """
    y_true, proba = np.asarray(y_true), np.asarray(proba)
    if not (y_true == 1).any():
        raise ValueError("choose_threshold needs at least one positive case")
    for threshold in np.unique(proba)[::-1]:  # highest first
        if recall_score(y_true, proba >= threshold) >= target_recall:
            return float(threshold)
    raise ValueError(f"no threshold reaches recall {target_recall}")


def plot_roc(y_true, proba, title: str, path: Path) -> Path:
    fpr, tpr, _ = roc_curve(y_true, proba)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(fpr, tpr, color=LINE_COLOR, lw=2, label=f"AUC = {roc_auc_score(y_true, proba):.3f}")
    ax.plot([0, 1], [0, 1], color=REFERENCE_COLOR, lw=1, ls="--", label="Guessing (0.5)")
    ax.set(xlabel="False positive rate", ylabel="True positive rate (recall)", title=title)
    ax.set_aspect("equal")
    ax.legend(loc="lower right", frameon=False)
    return _save(fig, path)


def plot_confusion(y_true, proba, threshold: float, title: str, path: Path) -> Path:
    predicted = (np.asarray(proba) >= threshold).astype(int)
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ConfusionMatrixDisplay.from_predictions(
        y_true,
        predicted,
        labels=[0, 1],
        display_labels=["No disease", "Disease"],
        cmap="Blues",
        colorbar=False,
        ax=ax,
    )
    ax.set_title(f"{title}\nthreshold {threshold:.3f}")
    return _save(fig, path)


def _save(fig, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)  # otherwise figures pile up in memory
    return path
