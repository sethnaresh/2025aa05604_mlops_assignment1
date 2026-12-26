"""Exploratory figures for the cleaned dataset.

    python -m heart_disease.eda

Each function draws one figure, saves it and returns its path. The notebook calls the same
functions, so the notebook and the report always show identical figures.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files; CI and containers have no display

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from heart_disease import config  # noqa: E402
from heart_disease.data import load_clean  # noqa: E402

# One colour per class in every figure. The pair stays distinct for colour-blind readers.
CLASS_NAMES = {0: "No disease", 1: "Disease"}
CLASS_COLORS = {0: "#257de0", 1: "#f47230"}
TEXT = "#191919"
MUTED = "#666666"
GRID = "#e7e7e7"
# Blue is negative, red is positive, grey is no correlation.
DIVERGING = LinearSegmentedColormap.from_list("blue_red", ["#257de0", "#efefef", "#ec4647"])

STYLE = {
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titlelocation": "left",
    "axes.edgecolor": "#c2c2c2",
    "axes.labelcolor": MUTED,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "grid.color": GRID,
    "text.color": TEXT,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "legend.frameon": False,
}

NUMERIC_LABELS = {
    "age": "Age (years)",
    "trestbps": "Resting blood pressure (mm Hg)",
    "chol": "Cholesterol (mg/dl)",
    "thalach": "Maximum heart rate (bpm)",
    "oldpeak": "Exercise ST depression",
    "ca": "Major vessels seen (0-3)",
}
CODE_LABELS = {
    "sex": ("Sex", {0: "female", 1: "male"}),
    "cp": (
        "Chest pain type",
        {1: "typical angina", 2: "atypical angina", 3: "non-anginal", 4: "asymptomatic"},
    ),
    "fbs": ("Fasting blood sugar > 120", {0: "no", 1: "yes"}),
    "restecg": ("Resting ECG", {0: "normal", 1: "ST-T abnormal", 2: "LV hypertrophy"}),
    "exang": ("Exercise-induced angina", {0: "no", 1: "yes"}),
    "slope": ("ST segment slope", {1: "up", 2: "flat", 3: "down"}),
    "thal": ("Thallium scan", {3: "normal", 6: "fixed defect", 7: "reversible defect"}),
}


def plot_class_balance(df: pd.DataFrame, path: Path) -> Path:
    counts = df[config.TARGET].value_counts().sort_index()
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(5, 4))
        bars = ax.bar(
            [CLASS_NAMES[c] for c in counts.index],
            counts,
            width=0.5,
            color=[CLASS_COLORS[c] for c in counts.index],
        )
        ax.bar_label(bars, [f"{n} ({n / len(df):.1%})" for n in counts], padding=3)
        ax.set(ylabel="Patients", title=f"Class balance ({len(df)} patients)")
        ax.margins(y=0.12)
        ax.grid(axis="y")
        return _save(fig, path)


def plot_missing_values(df: pd.DataFrame, path: Path) -> Path:
    missing = df[config.FEATURE_NAMES].isna().sum()[::-1]  # first feature at the top
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(6, 4.5))
        bars = ax.barh(missing.index, missing, height=0.6, color=CLASS_COLORS[0])
        ax.bar_label(bars, [f"{n} ({n / len(df):.1%})" for n in missing], padding=4)
        ax.set(xlabel="Missing values", title=f"Missing values per feature ({len(df)} rows)")
        ax.set_xlim(0, max(1, missing.max()) * 1.25)
        ax.xaxis.get_major_locator().set_params(integer=True)
        return _save(fig, path)


def plot_numeric_histograms(df: pd.DataFrame, path: Path) -> Path:
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(2, 3, figsize=(12, 7), layout="constrained")
        for ax, name in zip(axes.flat, config.NUMERIC_FEATURES, strict=True):
            values = df[name].dropna()
            # ca is a count from 0 to 3, so give each value its own bar.
            bins = np.arange(-0.5, 4) if name == "ca" else np.histogram_bin_edges(values, 18)
            for code, label in CLASS_NAMES.items():
                group = df.loc[df[config.TARGET] == code, name].dropna()
                color = CLASS_COLORS[code]
                ax.hist(group, bins, color=color, alpha=0.25)
                ax.hist(group, bins, color=color, histtype="step", lw=2, label=label)
            ax.set(title=name, xlabel=NUMERIC_LABELS[name])
            ax.grid(axis="y")
        for ax in axes[:, 0]:
            ax.set_ylabel("Patients")
        axes[1, 2].set_xticks(range(4))
        fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside upper right", ncols=2)
        return _save(fig, path)


def disease_rates(df: pd.DataFrame, name: str) -> pd.DataFrame:
    """Share of patients with disease, and group size, for each code of one feature."""
    return df.groupby(name)[config.TARGET].agg(rate="mean", patients="size")


def plot_categorical_disease_rate(df: pd.DataFrame, path: Path) -> Path:
    overall = df[config.TARGET].mean()
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(4, 2, figsize=(11, 10), layout="constrained")
        for ax, (name, (title, codes)) in zip(axes.flat, CODE_LABELS.items(), strict=False):
            rates = disease_rates(df, name)[::-1]
            labels = [codes[int(code)] for code in rates.index]
            bars = ax.barh(labels, rates["rate"], height=0.6, color=CLASS_COLORS[1])
            texts = [
                f"{r:.0%} (n={n})" for r, n in zip(rates["rate"], rates["patients"], strict=True)
            ]
            # The white box keeps the dashed line from running through the text.
            box = {"facecolor": "white", "edgecolor": "none", "pad": 1}
            ax.bar_label(bars, texts, padding=5, bbox=box)
            ax.axvline(overall, color=MUTED, lw=1, ls="--", zorder=0)
            ax.set(title=f"{title} ({name})", xlim=(0, 1))
            ax.xaxis.set_major_formatter("{x:.0%}")
        axes[3, 0].set_xlabel("Patients with disease")
        axes[2, 1].set_xlabel("Patients with disease")
        note = axes[3, 1]
        note.axis("off")
        note.text(
            0,
            0.5,
            f"Dashed line: overall rate, {overall:.0%}.\n"
            "n is the group size. A rate from a very small\ngroup is not reliable.",
            va="center",
            color=MUTED,
        )
        return _save(fig, path)


def correlations(df: pd.DataFrame) -> pd.DataFrame:
    """Pearson correlations of the numeric and binary features and the target.

    cp, restecg, slope and thal are left out: their codes are names, not amounts, so a
    correlation with the code would mean little. Their disease rates are plotted instead.
    """
    codes_only = config.CATEGORICAL_FEATURES
    return df[[name for name in df.columns if name not in codes_only]].corr()


def plot_correlation_heatmap(df: pd.DataFrame, path: Path) -> Path:
    corr = correlations(df).round(2) + 0.0  # adding 0.0 turns -0.0 into 0.0
    # The matrix is symmetric, so show each pair once.
    upper = np.triu(np.ones_like(corr, dtype=bool))
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(8, 6.5))
        sns.heatmap(
            corr.iloc[1:, :-1],
            mask=upper[1:, :-1],
            cmap=DIVERGING,
            vmin=-1,
            vmax=1,
            annot=True,
            fmt=".2f",
            annot_kws={"color": TEXT},
            linewidths=2,
            linecolor="white",
            cbar_kws={"label": "Pearson correlation", "shrink": 0.8},
            ax=ax,
        )
        ax.set_title("Correlation of numeric and binary features with each other and the target")
        ax.tick_params(length=0)
        ax.tick_params(axis="y", rotation=0)
        return _save(fig, path)


def plot_hr_vs_age(df: pd.DataFrame, path: Path) -> Path:
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(7.5, 5))
        for code, marker in ((0, "o"), (1, "^")):  # shape as well as colour
            group = df[df[config.TARGET] == code]
            ax.scatter(
                group["age"],
                group["thalach"],
                s=42,
                marker=marker,
                color=CLASS_COLORS[code],
                edgecolor="white",
                linewidth=0.8,
                label=CLASS_NAMES[code],
            )
        ages = np.array([df["age"].min(), df["age"].max()])
        ax.plot(ages, 220 - ages, color=TEXT, lw=1.5, ls="--", label="Expected: 220 - age")
        ax.set(
            xlabel=NUMERIC_LABELS["age"],
            ylabel=NUMERIC_LABELS["thalach"],
            title="Maximum heart rate against age",
        )
        ax.grid()
        ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
        return _save(fig, path)


FIGURES = {
    "class_balance.png": plot_class_balance,
    "missing_values.png": plot_missing_values,
    "numeric_histograms.png": plot_numeric_histograms,
    "categorical_disease_rate.png": plot_categorical_disease_rate,
    "correlation_heatmap.png": plot_correlation_heatmap,
    "hr_vs_age.png": plot_hr_vs_age,
}


def make_all_figures(df: pd.DataFrame, out_dir: Path = config.FIGURES_DIR) -> list[Path]:
    return [plot(df, Path(out_dir) / filename) for filename, plot in FIGURES.items()]


def _save(fig, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def main() -> int:
    try:
        for path in make_all_figures(load_clean()):
            print(f"wrote {path}")
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
