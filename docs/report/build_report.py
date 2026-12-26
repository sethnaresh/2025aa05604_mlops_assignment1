"""Build docs/report/report.docx from the saved results, figures and screenshots.

    python -m pip install python-docx      (not needed by the project itself)
    python docs/report/build_report.py

Scores are read from models/metadata.json and reports/model_comparison.csv, so the report cannot
disagree with the model. A screenshot that is not in screenshots/ yet is marked as pending.
Rebuilding overwrites report.docx, so make lasting text changes here, or edit the Word file last.
"""

# ruff: noqa: E501  (long lines of report text)
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
FIGURES = ROOT / "reports" / "figures"
SHOTS = ROOT / "screenshots"
NAVY = RGBColor(0x1F, 0x3A, 0x5F)

meta = json.loads((ROOT / "models" / "metadata.json").read_text(encoding="utf-8"))
with open(ROOT / "reports" / "model_comparison.csv", newline="", encoding="utf-8") as file:
    models = {row["model"]: row for row in csv.DictReader(file)}
test, oof = meta["test_metrics"], meta["oof_metrics_at_threshold"]
chosen = models[meta["model_name"]]
assert meta["model_name"] == "logreg_raw", "The text describes logreg_raw; rewrite it"

doc = Document()
pending = []


def set_up_styles():
    section = doc.sections[0]
    section.page_width, section.page_height = Cm(21), Cm(29.7)
    section.left_margin = section.right_margin = Cm(2.3)
    section.top_margin = section.bottom_margin = Cm(2)
    normal = doc.styles["Normal"]
    normal.font.name, normal.font.size = "Calibri", Pt(11)
    normal.paragraph_format.space_after = Pt(6)
    for name, size in (("Title", 24), ("Heading 1", 15), ("Heading 2", 12)):
        style = doc.styles[name]
        style.font.name, style.font.size, style.font.color.rgb = "Calibri", Pt(size), NAVY
        # The theme font would otherwise override the name set above.
        fonts = style.element.rPr.rFonts
        for key in ("asciiTheme", "hAnsiTheme", "eastAsiaTheme", "cstheme"):
            fonts.attrib.pop(qn(f"w:{key}"), None)
    doc.styles["Heading 1"].paragraph_format.space_before = Pt(14)
    doc.styles["Heading 1"].paragraph_format.space_after = Pt(4)
    doc.styles["Heading 2"].paragraph_format.space_before = Pt(8)
    doc.styles["Heading 2"].paragraph_format.space_after = Pt(3)
    caption = doc.styles["Caption"]
    caption.font.name, caption.font.size, caption.font.color.rgb = "Calibri", Pt(9.5), NAVY
    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = footer.add_run()
    for kind, text in (("begin", None), (None, "PAGE"), ("end", None)):
        if kind:
            element = OxmlElement("w:fldChar")
            element.set(qn("w:fldCharType"), kind)
        else:
            element = OxmlElement("w:instrText")
            element.text = text
        run._r.append(element)


def heading(text, level=1):
    doc.add_heading(text, level)


def para(text, style=None):
    """Add a paragraph; text between ** is bold."""
    paragraph = doc.add_paragraph(style=style)
    for index, part in enumerate(text.split("**")):
        paragraph.add_run(part).bold = index % 2 == 1
    return paragraph


def bullets(*items):
    for item in items:
        para(item, "List Bullet").paragraph_format.space_after = Pt(3)


def code(text):
    for line in text.strip().splitlines():
        paragraph = doc.add_paragraph()
        paragraph.paragraph_format.space_after = Pt(0)
        paragraph.paragraph_format.left_indent = Cm(0.5)
        paragraph.paragraph_format.keep_with_next = True
        run = paragraph.add_run(line)
        run.font.name, run.font.size = "Consolas", Pt(9)
    paragraph.paragraph_format.space_after = Pt(6)
    paragraph.paragraph_format.keep_with_next = False


def table(header, rows, widths, bold_row=None):
    grid = doc.add_table(rows=1, cols=len(header), style="Light Grid Accent 1")
    grid.autofit = False
    for _ in rows:
        grid.add_row()
    for r, values in enumerate([header, *rows]):
        row_properties = grid.rows[r]._tr.get_or_add_trPr()
        row_properties.append(OxmlElement("w:cantSplit"))
        for c, value in enumerate(values):
            cell = grid.cell(r, c)
            cell.width = Cm(widths[c])
            paragraph = cell.paragraphs[0]
            paragraph.paragraph_format.space_after = Pt(1)
            run = paragraph.add_run(str(value))
            run.font.size = Pt(9.5)
            run.bold = r == 0 or r - 1 == bold_row
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def own_words(prompt):
    """Mark a place where the student explains a decision personally."""
    own_words_prompts.append(prompt)
    paragraph = para(f"[IN YOUR OWN WORDS: {prompt}]")
    for run in paragraph.runs:
        run.font.color.rgb = RGBColor(0xB0, 0x20, 0x20)


own_words_prompts = []
number = 0


def picture(path, caption, width=15.0):
    global number
    number += 1
    if path.exists():
        doc.add_picture(str(path), width=Cm(width))
        doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        doc.paragraphs[-1].paragraph_format.keep_with_next = True
    else:
        pending.append(path.name)
        paragraph = para(f"[SCREENSHOT PENDING: screenshots/{path.name}]")
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        paragraph.paragraph_format.keep_with_next = True
        for run in paragraph.runs:
            run.font.color.rgb = RGBColor(0xB0, 0x20, 0x20)
    line = doc.add_paragraph(f"Figure {number}. {caption}", style="Caption")
    line.alignment = WD_ALIGN_PARAGRAPH.CENTER


def draw_architecture(path):
    fig, ax = plt.subplots(figsize=(10, 5.2))
    ax.set(xlim=(0, 100), ylim=(0, 58))
    ax.axis("off")
    boxes = {
        "uci": (10, 50, "UCI Cleveland file\n(checksum verified)"),
        "csv": (36, 50, "Cleaned CSV\n303 rows"),
        "eda": (62, 50, "EDA notebook\nand figures"),
        "train": (36, 34, "Training\nsplit, tune, choose,\nset threshold"),
        "mlflow": (10, 34, "MLflow\nruns, plots, registry"),
        "bundle": (62, 34, "Model bundle\npipeline + metadata"),
        "ci": (10, 14, "GitHub Actions\nlint, test, train,\nbuild, smoke test"),
        "image": (62, 18, "Docker image\nFastAPI, non-root"),
        "k8s": (88, 26, "Kubernetes\n2 pods,\nload balancer"),
        "compose": (88, 10, "docker compose\nAPI, Prometheus,\nGrafana"),
    }
    colours = {"ci": "#FCE8D5", "k8s": "#DDF0E3", "compose": "#DDF0E3", "image": "#DDF0E3"}
    for key, (x, y, text) in boxes.items():
        style = {"boxstyle": "round,pad=0.5", "fc": colours.get(key, "#E4ECF7"), "ec": "#1F3A5F"}
        ax.text(x, y, text, ha="center", va="center", fontsize=10, bbox=style, zorder=3)
    arrows = [
        ((19, 50), (28, 50)),
        ((44, 50), (53, 50)),
        ((36, 46), (36, 40)),
        ((27, 34), (20, 34)),
        ((46, 34), (52, 34)),
        ((62, 30), (62, 22)),
        ((71, 19), (80, 25)),
        ((71, 17), (79, 11)),
        ((19, 14), (52, 17)),
    ]
    for start, end in arrows:
        ax.annotate("", end, start, arrowprops={"arrowstyle": "->", "color": "#1F3A5F", "lw": 1.5})
    ax.text(35, 12, "builds and tests", ha="center", fontsize=9, color="#1F3A5F")
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def score(name, metric, digits=3):
    return f"{float(models[name][f'cv_{metric}_mean']):.{digits}f}"


set_up_styles()

# ---------------------------------------------------------------- Title and overview
doc.add_heading("Heart disease risk prediction: an end-to-end MLOps pipeline", 0)
para("Machine Learning Operations (AIMLCZG523), Assignment 01")
para("**Student:** <STUDENT NAME / ID>")
para("**Code repository:** https://github.com/sethnaresh/2025aa05604_mlops_assignment1")
para("**Video:** <VIDEO LINK>")

heading("1. Project overview")
para(
    "This project predicts whether a patient has heart disease from 13 routine measurements and "
    "serves the prediction through a monitored API. It covers the full path: a verified data "
    "download, exploratory analysis, tuned and tracked models, a packaged pipeline, automated "
    "tests, continuous integration, a container, Kubernetes manifests and a monitoring dashboard."
)
para(
    f"The chosen model is a logistic regression with a cross-validated ROC-AUC of "
    f"{score('logreg_raw', 'roc_auc')}. On {meta['n_test']} patients held back until the end, it "
    f"found 27 of the 28 with disease and raised 10 false alarms. It is a teaching project and "
    f"not a medical device."
)
draw_architecture(HERE / "architecture.png")
heading("2. Architecture")
picture(HERE / "architecture.png", "From the data file to the deployed, monitored API.", 15.5)
para(
    "Training and serving share the same schema, the same loading code and the same fitted "
    "scikit-learn Pipeline. The API never repeats a preprocessing step in its own code, so "
    "predictions in production are prepared exactly as they were in training."
)

# ---------------------------------------------------------------- Setup
heading("3. Setup and access")
para("The project needs Python 3.13.5. From the repository root in PowerShell:")
code(
    """
python -m venv .venv
.venv\\Scripts\\Activate.ps1
python -m pip install -r requirements-dev.txt
python -m heart_disease.data
python -m heart_disease.eda
python -m heart_disease.train
python -m pytest --cov
"""
)
para(
    "Every package version is pinned, including indirect dependencies, and the same Python version "
    "is used on the local machine, in CI and in the container. After deployment (section 9) the API "
    "is available on the local machine at http://localhost:8080, with interactive documentation at "
    "/docs. The README has the full command list."
)

# ---------------------------------------------------------------- EDA
heading("4. Data and exploratory analysis")
para(
    "The data is the processed Cleveland file from the UCI repository: 303 patients, 13 features "
    "and a diagnosis from 0 to 4, converted to 0 (no disease) or 1 (any disease). Cleveland is the "
    "only one of the four sites with nearly complete columns. The download script checks the "
    "file's SHA-256 checksum, so a changed or truncated file is rejected."
)
picture(FIGURES / "class_balance.png", "Class balance: 164 without disease, 139 with.", 7.5)
bullets(
    "**Class balance.** 54.1% have no disease and 45.9% do. No resampling is needed, but accuracy "
    "only means something above 54.1%.",
    "**Missing values.** Six cells are missing (four in ca, two in thal). They are filled inside "
    "the model pipeline, because filling them earlier would use information from test patients.",
    "**Strongest signals.** Patients with disease reach a lower maximum heart rate (median 142 "
    "against 161) and show more ST depression (1.4 against 0.2).",
    "**Weak signals.** Cholesterol and fasting blood sugar have almost no correlation with the "
    "target (0.09 and 0.03).",
)
picture(FIGURES / "numeric_histograms.png", "Numeric features by class.", 15)
picture(
    FIGURES / "categorical_disease_rate.png", "Disease rate by category, with group sizes.", 14.5
)
para(
    "Of the patients with asymptomatic chest pain, 73% have disease, more than for any other type. "
    "They may have been referred for other reasons, but the data cannot confirm this. The rate "
    "does not rise steadily with the category codes, so the codes are one-hot encoded and not "
    "treated as amounts. Only 97 of the 303 patients are women, so results for women are less "
    "certain."
)
picture(FIGURES / "correlation_heatmap.png", "Correlation between ordered features.", 10)

# ---------------------------------------------------------------- Modelling
heading("5. Features and models")
heading("Preparing the features", 2)
para(
    f"The data is split first, 80/20 and stratified: {meta['n_train']} training and "
    f"{meta['n_test']} test patients. Everything after that is learned from training patients only. "
    "One Pipeline fills missing values, standardises the numeric features and one-hot encodes the "
    "categories. During cross-validation the whole Pipeline is refitted on each fold, which "
    "prevents leakage."
)
para(
    "One feature was engineered: maximum heart rate as a share of the usual estimate for the "
    "patient's age, 220 minus age. A rate of 150 is ordinary at 70 but low at 30. The same model was "
    "trained with and without it to measure its value."
)
heading("Tuning and comparison", 2)
para(
    "Each candidate was tuned with GridSearchCV using stratified 5-fold cross-validation, scored "
    "by ROC-AUC. The logistic regression grid covered penalty strength (0.1 to 100) and class "
    "weights. The random forest grid covered depth, leaf size and features per split, with 300 "
    "trees. A majority-class baseline sets the floor."
)
labels = {
    "baseline": "Majority baseline",
    "logreg_raw": "Logistic regression (chosen)",
    "logreg": "Logistic regression + heart-rate feature",
    "random_forest": "Random forest",
}
table(
    ["Model", "ROC-AUC (std)", "Accuracy", "Precision", "Recall", "F1"],
    [
        [
            label,
            f"{score(name, 'roc_auc')} ({float(models[name]['cv_roc_auc_std']):.3f})",
            *(score(name, metric) for metric in ("accuracy", "precision", "recall", "f1")),
        ]
        for name, label in labels.items()
    ],
    [5.6, 3.0, 1.9, 1.9, 1.9, 1.9],
    bold_row=1,
)
para(
    "The table shows 5-fold means on the training patients, at a threshold of 0.5. The selection "
    "rule, fixed in advance, takes the simplest model within one standard error of the best, "
    "because small differences between five folds are mostly noise. Here the simplest candidate "
    "also had the highest score."
)
para(
    f"**The engineered feature did not help** (ROC-AUC {score('logreg', 'roc_auc', 4)} with it, "
    f"{score('logreg_raw', 'roc_auc', 4)} without). It has a correlation of 0.93 with maximum heart "
    "rate, and the model already knows the patient's age, so it was left out."
)
own_words("why you agree, or not, with choosing the simpler model here")
heading("Choosing the threshold", 2)
para(
    "In screening, missing a sick patient is worse than a false alarm. The threshold is therefore "
    "the highest value that keeps recall at 0.90 or more on out-of-fold training predictions, which "
    f"gives {meta['threshold']:.3f} instead of 0.5. The test patients were scored once, at the end."
)
table(
    ["At the chosen threshold", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC"],
    [
        [name, *(f"{m[k]:.3f}" for k in ("accuracy", "precision", "recall", "f1", "roc_auc"))]
        for name, m in (
            (f"Out-of-fold ({meta['n_train']} patients)", oof),
            (f"Test ({meta['n_test']} patients)", test),
        )
    ],
    [5.6, 2.1, 2.1, 2.1, 2.1, 2.1],
)
para(
    "The test set is small: one patient changes accuracy by about 1.6 points. The test ROC-AUC is "
    "higher than the cross-validated one, which is more likely luck than skill, so the "
    "cross-validated figure is the better guide to future performance. The probabilities were not "
    "calibrated and are best read as risk scores."
)

own_words("why 27 of 28 found is worth 10 false alarms, and when it would not be")

# ---------------------------------------------------------------- MLflow
heading("6. Experiment tracking")
para(
    "Every training run is logged to MLflow with its parameters, cross-validated metrics, ROC "
    "curve, confusion matrix, full grid-search results and fitted model. A final run records the "
    "threshold and the test metrics, and registers the chosen model as a new version. The model's "
    "metadata file stores that run's ID, so the deployed model can be traced back to its experiment."
)
picture(
    SHOTS / "mlflow_runs.png", "MLflow: the four candidates and the final run, with their models."
)
picture(
    SHOTS / "mlflow_final_run.png",
    "MLflow: the final run, with its metrics and registered model version.",
    7.5,
)

# ---------------------------------------------------------------- Packaging
heading("7. Packaging, tests and CI")
para(
    "The model is saved with joblib as one Pipeline, next to a metadata file holding the threshold, "
    "metrics, library versions and the model's checksum. The loader refuses a model whose checksum "
    f"does not match. The version, {meta['model_version']}, includes part of that checksum, and "
    "training twice on the same machine gives the same version. Training on Linux gave the same scores "
    "to three decimals but a different checksum, so the version identifies the saved file, not its quality."
)
para(
    "The pytest suite covers cleaning, features, evaluation, training, prediction, the API and "
    "whether the deployment files agree on ports, names and metrics. The GitHub Actions workflow "
    "runs four jobs in order, and any failure stops it:"
)
table(
    ["Job", "What it does", "Uploaded for each run"],
    [
        ["lint", "Ruff lint and format checks", "Log only"],
        ["test", "All tests with coverage", "Test and coverage reports"],
        ["train", "Trains again; fails if ROC-AUC is below 0.80", "Model, MLflow store, figures"],
        ["docker", "Builds the image, runs it, checks the user, smoke test", "Container logs"],
    ],
    [2.0, 8.4, 5.8],
)
picture(SHOTS / "ci_success.png", "A successful CI run.")
picture(SHOTS / "ci_artifacts.png", "Artifacts uploaded by the run.", 11)

# ---------------------------------------------------------------- API
heading("8. The API and its container")
para(
    "The FastAPI service has four main endpoints: /predict, /health, /ready and /metrics. Input is "
    "checked against the schema, and an invalid value gets a 422 response naming the field. A value "
    "that is valid but outside the training range is accepted with a warning. Example response:"
)
code(
    """
{"prediction": 1, "label": "disease", "confidence": 0.998, "probability": 0.998,
 "threshold": 0.316, "model_version": "VERSION", "warnings": []}
""".replace("VERSION", meta["model_version"])
)
para(
    "Confidence is the probability of the predicted class. Because the threshold is below 0.5, a "
    "borderline patient can be flagged with a confidence below 0.5, which marks a cautious call."
)
para(
    "The image contains only the serving packages, runs as a non-root user and has a health check. "
    "The smoke test sends a high-risk, a low-risk and an invalid patient to the running container."
)
picture(SHOTS / "docker_smoke_test.png", "The container answering the smoke test.")
picture(SHOTS / "swagger_ui.png", "Interactive API documentation.", 10)

# ---------------------------------------------------------------- Kubernetes
heading("9. Deployment to Kubernetes")
para(
    "The target is Docker Desktop's local Kubernetes cluster. The Deployment runs two pods, so one "
    "can be replaced while the other answers. A LoadBalancer Service exposes them on port 8080. "
    "Readiness checks keep traffic away from a pod until its model has loaded, and liveness checks "
    "restart a stuck one. The pods run without root rights and with a read-only file system."
)
code(
    """
kubectl apply -f k8s/deployment.yaml -f k8s/service.yaml
kubectl rollout status deployment/heart-disease-api --timeout=180s
python scripts/smoke_test.py --url http://localhost:8080
"""
)
picture(SHOTS / "k8s_resources.png", "Deployment, pods and load balancer.")
picture(SHOTS / "k8s_smoke_test.png", "Smoke test through the load balancer, and the pod logs.")
para(
    "To test recovery, one pod was deleted while 100 predictions were sent one after another. All 100 "
    "succeeded, and Kubernetes started a replacement pod."
)
para(
    "One problem was specific to this machine. The antivirus re-signs HTTPS traffic, so kubectl "
    "rejected the cluster's certificate. Switching the check off would have hidden the problem, so "
    "scripts/kubectl.ps1 runs kubectl from a container instead, where the real certificate is checked."
)

# ---------------------------------------------------------------- Monitoring
heading("10. Monitoring and logging")
para(
    "Each request produces one JSON log line with a request ID, status, latency and result. Patient "
    "values are never logged, because they are health data. Prometheus collects the metrics, and a "
    "provisioned Grafana dashboard shows request rate, errors, latency, predictions and input drift. "
    "This stack runs with docker compose and watches the API there, not the Kubernetes pods."
)
para(
    "True diagnoses arrive late or never, so live accuracy cannot be measured. The API watches its "
    "inputs instead: for each numeric feature, it reports how far the recent mean has moved from the "
    "training mean, in training standard deviations. The window is the last 100 patients, and an "
    "alert is raised when a score stays beyond 0.5 for ten minutes."
)
para(
    "In a local test with 300 normal requests, every score stayed below 0.5. The highest, 0.40, came "
    "at the start, when the window held few patients. Then 220 requests with older patients and higher "
    "cholesterol raised those two scores to 1.15 and 1.67, while the others ended below 0.2."
)
picture(SHOTS / "prometheus_targets.png", "Prometheus scraping the API.")
picture(SHOTS / "grafana_dashboard.png", "Dashboard with normal traffic.", 13.5)
picture(SHOTS / "grafana_drift.png", "Drift scores after the shifted traffic.", 13.5)

# ---------------------------------------------------------------- Limits
heading("11. Limitations and next steps")
bullets(
    "**Small, old, single-site data.** 303 patients, all referred for heart tests. The model should "
    "be checked on other hospitals before any wider claim.",
    "**Uneven coverage.** With 97 women in the data, performance by sex should be measured on a "
    "larger sample.",
    "**Uncalibrated scores.** Calibration would make the probability easier to interpret.",
    "**Local deployment.** A public deployment would need an image registry, HTTPS and "
    "authentication, and Prometheus inside the cluster.",
)
heading("What I learned", 2)
own_words("what surprised you, what went wrong, and what you would do differently")
heading("Declaration", 2)
para("<STUDENT: state the tools and assistance used, as the course rules require>")
heading("References", 2)
para(
    "Janosi, A., Steinbrunn, W., Pfisterer, M. and Detrano, R. (1989). Heart Disease. UCI Machine "
    "Learning Repository."
)

doc.core_properties.author = ""
doc.core_properties.title = "Heart disease risk prediction: an end-to-end MLOps pipeline"
doc.save(HERE / "report.docx")
print("wrote docs/report/report.docx")
print("pending screenshots:", ", ".join(pending) or "none")
print("sections for you to write:", len(own_words_prompts))
