"""FastAPI service: /predict, health checks and Prometheus metrics.

Run one worker process per container and add replicas to scale, because the metrics are
held in the memory of the process:

    python -m uvicorn heart_disease.api.main:app --port 8000
"""

import json
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST

from heart_disease import config
from heart_disease.api.logging_config import (
    configure_logging,
    describe_exception,
    request_id_from,
)
from heart_disease.api.monitoring import Monitoring, method_label
from heart_disease.api.schemas import PatientFeatures, PredictionResponse
from heart_disease.bundle import ModelBundle, load_bundle

SERVICE_NAME = "heart-disease-api"
DISCLAIMER = "Teaching project. Not a medical device and not for clinical use."

# Called every few seconds by Docker, Kubernetes and Prometheus. Successful calls are logged
# at DEBUG so they do not bury the real requests; failures are always logged.
PROBE_PATHS = {"/health", "/ready", "/metrics"}


def create_app(model_dir: Path | None = None) -> FastAPI:
    """Build the app. ``model_dir=None`` means ``config.MODEL_DIR``."""
    model_dir = Path(model_dir) if model_dir is not None else config.MODEL_DIR
    logger = configure_logging(os.getenv("LOG_LEVEL", "INFO"))
    monitoring = Monitoring(drift_window=int(os.getenv("DRIFT_WINDOW", "100")))

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.bundle = None
        try:
            app.state.bundle = load_bundle(model_dir)
        except Exception as error:  # any cause: stay up so that it can be read from the logs
            logger.error(
                "model_load_failed",
                extra={"fields": {**describe_exception(error), "error": str(error)}},
            )
        else:
            monitoring.record_model(app.state.bundle)
            logger.info(
                "model_loaded",
                extra={"fields": {"model_version": app.state.bundle.metadata["model_version"]}},
            )
        yield

    app = FastAPI(
        title="Heart Disease Risk API",
        version=config.MODEL_RELEASE,
        description=f"Estimates the risk of heart disease from 13 clinical values. {DISCLAIMER}",
        lifespan=lifespan,
    )
    app.state.monitoring = monitoring

    @app.middleware("http")
    async def observe_request(request: Request, call_next):
        """Give every request an ID, one log line and its metrics."""
        started = time.perf_counter()
        request.state.request_id = request_id_from(request.headers.get("X-Request-ID"))
        request.state.log_fields = {}
        try:
            response = await call_next(request)
        except Exception as error:
            # Answer here instead of re-raising: the server would log the error message,
            # which may contain patient values.
            logger.error(
                "unhandled_error",
                extra={
                    "fields": {
                        "request_id": request.state.request_id,
                        **describe_exception(error),
                    }
                },
            )
            response = JSONResponse({"detail": "internal server error"}, status_code=500)
        response.headers["X-Request-ID"] = request.state.request_id

        seconds = time.perf_counter() - started
        # Use the route template, never the raw path. In metrics, callers could otherwise create
        # unlimited series; in logs, a mistaken URL could reveal patient values.
        route = request.scope.get("route")
        endpoint = route.path if route is not None else "unmatched"
        monitoring.record_request(request.method, endpoint, response.status_code, seconds)

        log = (
            logger.debug if endpoint in PROBE_PATHS and response.status_code < 400 else logger.info
        )
        log(
            "request",
            extra={
                "fields": {
                    "request_id": request.state.request_id,
                    "method": method_label(request.method),
                    "path": endpoint,
                    "status": response.status_code,
                    "duration_ms": round(seconds * 1000, 2),
                    **request.state.log_fields,
                }
            },
        )
        return response

    @app.exception_handler(RequestValidationError)
    async def invalid_input(request: Request, error: RequestValidationError) -> Response:
        """Return 422 with the reason, and note only the names of the bad fields for the log.

        FastAPI's own handler also echoes the input, which turns a NaN in the request into a
        500 because NaN cannot be written as JSON. json.dumps escapes any odd characters.
        """
        problems = [{key: e[key] for key in ("type", "loc", "msg")} for e in error.errors()]
        names = {str(part) for problem in problems for part in problem["loc"]}
        # Unknown names come from the caller and could contain anything, so do not log them.
        known = sorted(names & set(config.FEATURE_NAMES))
        request.state.log_fields = {"invalid_fields": known or ["other"]}
        body = json.dumps({"detail": problems})
        return Response(body, status_code=422, media_type="application/json")

    def loaded_bundle(request: Request) -> ModelBundle:
        bundle = request.app.state.bundle
        if bundle is None:
            raise HTTPException(status_code=503, detail="model not loaded")
        return bundle

    @app.get("/")
    def index() -> dict:
        return {
            "service": SERVICE_NAME,
            "version": config.MODEL_RELEASE,
            "links": {"docs": "/docs", "predict": "/predict", "metrics": "/metrics"},
            "disclaimer": DISCLAIMER,
        }

    @app.get("/health")
    def health() -> dict:
        """Liveness: the process answers. It does not depend on the model, because restarting
        the container would not repair a bad model file."""
        return {"status": "ok"}

    @app.get("/ready")
    def ready(request: Request) -> dict:
        """Readiness: send traffic here only when the model is loaded."""
        metadata = loaded_bundle(request).metadata
        return {
            "status": "ready",
            "model_name": metadata["model_name"],
            "model_version": metadata["model_version"],
        }

    @app.get("/metrics")
    def metrics() -> Response:
        return Response(monitoring.render(), headers={"Content-Type": CONTENT_TYPE_LATEST})

    # A plain def runs in a thread pool, so a slow prediction does not block health checks.
    @app.post("/predict", responses={503: {"description": "Model not loaded"}})
    def predict(patient: PatientFeatures, request: Request) -> PredictionResponse:
        """Predict heart disease for one patient."""
        bundle = loaded_bundle(request)
        record = patient.model_dump()
        [result] = bundle.predict([record])
        warnings = monitoring.record_prediction(record, result, bundle.metadata["training_stats"])
        version = bundle.metadata["model_version"]
        request.state.log_fields = {
            "prediction": result.prediction,
            "probability": result.probability,
            "model_version": version,
        }
        return PredictionResponse(
            prediction=result.prediction,
            label=result.label,
            confidence=result.confidence,
            probability=result.probability,
            threshold=bundle.threshold,
            model_version=version,
            request_id=request.state.request_id,
            warnings=warnings,
        )

    return app


app = create_app()
