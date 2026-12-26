"""Docker, compose, Kubernetes, Prometheus, Grafana and CI files must agree with each other.

These tests read the files only. They do not need Docker or a cluster, and they do not prove
that the image builds; CI does that.
"""

import json
import re

import pytest
import yaml
from fastapi.testclient import TestClient

from heart_disease.api.main import create_app
from heart_disease.api.monitoring import MIN_DRIFT_VALUES
from heart_disease.config import PROJECT_ROOT

NAME = "heart-disease-api"
IMAGE = "heart-disease-api:1.0.0"
YAML_FILES = [
    "docker-compose.yml",
    ".github/workflows/ci.yml",
    *(str(p.relative_to(PROJECT_ROOT)) for p in (PROJECT_ROOT / "k8s").glob("*.yaml")),
    *(str(p.relative_to(PROJECT_ROOT)) for p in (PROJECT_ROOT / "monitoring").rglob("*.yml")),
]


def read(path: str) -> str:
    return (PROJECT_ROOT / path).read_text(encoding="utf-8")


def load(path: str):
    return yaml.safe_load(read(path))


def dashboard_queries() -> list[str]:
    dashboard = json.loads(read("monitoring/grafana/dashboards/heart-api.json"))
    return [target["expr"] for panel in dashboard["panels"] for target in panel["targets"]]


def alert_rules() -> list[dict]:
    [group] = load("monitoring/prometheus/alerts.yml")["groups"]
    return group["rules"]


@pytest.fixture
def container():
    [container] = load("k8s/deployment.yaml")["spec"]["template"]["spec"]["containers"]
    return container


@pytest.fixture
def exposed_series(stub_model_dir, patient) -> dict[str, set[str]]:
    """Every series name the API really exposes after some traffic, with its label names."""
    with TestClient(create_app(stub_model_dir)) as client:
        for _ in range(MIN_DRIFT_VALUES):
            assert client.post("/predict", json=patient).status_code == 200
        client.get("/health")  # so that /metrics below already contains finished requests
        text = client.get("/metrics").text
    series: dict[str, set[str]] = {}
    for name, labels in re.findall(r"^(heart_\w+)(?:\{(.*)\})? ", text, re.MULTILINE):
        series.setdefault(name, set()).update(re.findall(r'(\w+)="', labels))
    return series


@pytest.mark.parametrize("path", YAML_FILES)
def test_yaml_files_parse(path):
    assert load(path)


def test_queries_use_only_metrics_and_labels_the_api_exposes(exposed_series):
    queries = dashboard_queries() + [rule["expr"] for rule in alert_rules()]
    for query in queries:
        names = set(re.findall(r"\bheart_\w+", query))
        assert names <= exposed_series.keys() or 'job="heart-api"' in query, query
        available = set().union(*(exposed_series.get(name, set()) for name in names))
        used = set(re.findall(r'(\w+)(?:=~|!~|!=|=)"', query))
        for group in re.findall(r"\bby \(([^)]*)\)", query):
            used |= {label.strip() for label in group.split(",")}
        assert used <= available | {"job"}, query


def test_dashboard_covers_every_metric_family(exposed_series):
    queries = " ".join(dashboard_queries())
    families = {re.sub(r"_(bucket|count|sum|created)$", "", name) for name in exposed_series}
    families = {name for name in families if name + "_total" not in exposed_series}
    assert [name for name in sorted(families) if name not in queries] == []


def test_alert_rules():
    assert {rule["alert"]: rule["for"] for rule in alert_rules()} == {
        "HeartApiDown": "1m",
        "HeartApiHighErrorRate": "5m",
        "HeartInputDrift": "10m",
    }


def test_alerts_fire_in_the_right_direction():
    expressions = {rule["alert"]: rule["expr"] for rule in alert_rules()}
    assert expressions["HeartApiDown"] == 'up{job="heart-api"} == 0'
    assert expressions["HeartInputDrift"] == "abs(heart_input_drift_score) > 0.5"
    assert expressions["HeartApiHighErrorRate"].endswith(" > 0.05")


def test_grafana_finds_its_data_source_and_dashboard():
    [source] = load("monitoring/grafana/provisioning/datasources/datasource.yml")["datasources"]
    dashboard = json.loads(read("monitoring/grafana/dashboards/heart-api.json"))
    used = {t["datasource"]["uid"] for panel in dashboard["panels"] for t in panel["targets"]}
    assert used == {source["uid"]}
    assert source["url"] == "http://prometheus:9090"

    [provider] = load("monitoring/grafana/provisioning/dashboards/dashboards.yml")["providers"]
    mounts = [v.split(":") for v in load("docker-compose.yml")["services"]["grafana"]["volumes"]]
    targets = {target: source for source, target, _ in mounts}
    assert targets[provider["options"]["path"]] == "./monitoring/grafana/dashboards"


def test_compose_services_ports_and_mounts():
    services = load("docker-compose.yml")["services"]
    assert services["api"]["image"] == IMAGE
    assert services["prometheus"]["image"] == "prom/prometheus:v3.17.0"
    assert services["grafana"]["image"] == "grafana/grafana:13.4.1"
    ports = {name: service["ports"] for name, service in services.items()}
    assert ports == {
        "api": ["127.0.0.1:8000:8000"],
        "prometheus": ["127.0.0.1:9090:9090"],
        "grafana": ["127.0.0.1:3000:3000"],
    }
    for service in services.values():
        for volume in service.get("volumes", []):
            assert (PROJECT_ROOT / volume.split(":")[0]).is_dir(), volume

    [scrape] = load("monitoring/prometheus/prometheus.yml")["scrape_configs"]
    assert scrape["job_name"] == "heart-api"
    assert scrape["static_configs"] == [{"targets": ["api:8000"]}]


def test_kubernetes_resources_fit_together(container):
    deployment, service = load("k8s/deployment.yaml"), load("k8s/service.yaml")
    ingress = load("k8s/ingress.yaml")
    assert {d["metadata"]["name"] for d in (deployment, service, ingress)} == {NAME}
    pod = deployment["spec"]["template"]
    assert deployment["spec"]["replicas"] == 2
    assert deployment["spec"]["selector"]["matchLabels"] == pod["metadata"]["labels"]
    assert service["spec"]["selector"] == pod["metadata"]["labels"]

    [container_port], [service_port] = container["ports"], service["spec"]["ports"]
    assert container_port == {"name": "http", "containerPort": 8000}
    assert (service_port["port"], service_port["targetPort"]) == (8080, "http")
    assert service["spec"]["type"] == "LoadBalancer"
    annotations = pod["metadata"]["annotations"]
    assert annotations["prometheus.io/port"] == "8000"
    assert annotations["prometheus.io/path"] == "/metrics"
    [rule] = ingress["spec"]["rules"]
    backend = rule["http"]["paths"][0]["backend"]["service"]
    assert backend == {"name": NAME, "port": {"name": service_port["name"]}}


def test_kubernetes_container_image_probes_and_security(container):
    assert (container["image"], container["imagePullPolicy"]) == (IMAGE, "IfNotPresent")
    probes = {
        name: (container[name]["httpGet"]["path"], container[name]["httpGet"]["port"])
        for name in ("startupProbe", "livenessProbe", "readinessProbe")
    }
    assert probes == {
        "startupProbe": ("/health", "http"),
        "livenessProbe": ("/health", "http"),
        "readinessProbe": ("/ready", "http"),
    }
    assert container["securityContext"] == {
        "allowPrivilegeEscalation": False,
        "readOnlyRootFilesystem": True,
        "capabilities": {"drop": ["ALL"]},
    }
    pod = load("k8s/deployment.yaml")["spec"]["template"]["spec"]
    assert pod["automountServiceAccountToken"] is False
    assert pod["securityContext"]["runAsNonRoot"] is True
    assert f"USER {pod['securityContext']['runAsUser']}\n" in read("Dockerfile")


def test_dockerfile_port_health_check_and_copied_paths():
    dockerfile = read("Dockerfile")
    assert "FROM python:3.13.5-slim-bookworm" in dockerfile
    assert "EXPOSE 8000" in dockerfile
    assert '"--port", "8000"]' in dockerfile
    assert "http://127.0.0.1:8000/health" in dockerfile

    # .dockerignore is an allow-list, so whatever is copied must be listed there with "!".
    allowed = {line[1:] for line in read(".dockerignore").splitlines() if line.startswith("!")}
    copied = []
    for line in re.findall(r"^COPY (.+)$", dockerfile, re.MULTILINE):
        copied += [path.rstrip("/") for path in line.split()[:-1]]
    assert copied == ["requirements-serve.txt", "constraints.txt", "src", "${MODEL_SOURCE}"]
    for path in [*copied[:-1], "models"]:  # "models" is the default MODEL_SOURCE
        assert path in allowed, path
        assert (PROJECT_ROOT / path).exists(), path
    assert "build/stub-model" in allowed


def test_ci_jobs_run_in_order_and_cannot_hide_failures():
    text = read(".github/workflows/ci.yml")
    workflow = yaml.safe_load(text)
    jobs = workflow["jobs"]
    assert {name: job.get("needs") for name, job in jobs.items()} == {
        "lint": None,
        "test": "lint",
        "train": "test",
        "docker": "train",
    }
    assert workflow["env"]["IMAGE"] == IMAGE
    assert workflow["permissions"] == {"contents": "read"}
    # "shell: bash" turns on pipefail, which the "| tee" steps rely on.
    assert workflow["defaults"]["run"]["shell"] == "bash"
    commands = [step.get("run", "") for job in jobs.values() for step in job["steps"]]
    assert not any("|| true" in command for command in commands)
    assert not any("continue-on-error" in step for job in jobs.values() for step in job["steps"])
    assert not any("continue-on-error" in job for job in jobs.values())


@pytest.mark.parametrize(
    ("job", "command"),
    [
        ("lint", "python -m ruff check ."),
        ("lint", "python -m ruff format --check ."),
        ("test", "python -m pytest --cov "),
        ("train", "python -m heart_disease.train "),
        ("docker", 'docker build -t "$IMAGE" .'),
        ("docker", 'test "$(docker exec heart-api id -u)" = "10001"'),
        ("docker", "python scripts/smoke_test.py --url http://localhost:8000"),
    ],
)
def test_ci_really_runs_each_check(job, command):
    steps = load(".github/workflows/ci.yml")["jobs"][job]["steps"]
    # The command must start a line, so "echo python -m pytest" does not count.
    running = [
        step
        for step in steps
        if any((line + " ").startswith(command) for line in step.get("run", "").splitlines())
    ]
    assert len(running) == 1
    assert "if" not in running[0]  # it must not be skippable


def test_python_version_is_the_same_in_ci_and_docker():
    version = load(".github/workflows/ci.yml")["env"]["PYTHON_VERSION"]
    assert f"FROM python:{version}-slim-bookworm" in read("Dockerfile")
