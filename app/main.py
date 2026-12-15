"""FastAPI service and dashboard for SpamShield."""

from __future__ import annotations

import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from spamshield import __version__
from spamshield.inference import ModelUnavailableError, _cache, get_classifier

from .schemas import (
    BatchRequest,
    BatchResponse,
    HealthResponse,
    MessageRequest,
    ModelInfo,
    Prediction,
    PredictionResponse,
)

APP_DIR = Path(__file__).resolve().parent
STATIC_DIR = APP_DIR / "static"
TEMPLATE_DIR = APP_DIR / "templates"


@asynccontextmanager
async def lifespan(application: FastAPI):
    # Warm the model so the first real request is fast. A missing model is not
    # fatal: /health reports it and prediction endpoints return HTTP 503.
    try:
        get_classifier()
    except (ModelUnavailableError, ValueError):
        pass
    yield
    _cache.clear()


app = FastAPI(
    title="SpamShield API",
    description=(
        "Explainable SMS spam detection with TF-IDF (word + character n-grams), "
        "handcrafted signals and a cross-validated linear classifier."
    ),
    version=__version__,
    lifespan=lifespan,
)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.middleware("http")
async def add_request_metadata(request: Request, call_next):
    request_id = request.headers.get("x-request-id", str(uuid.uuid4()))
    request.state.request_id = request_id
    started = time.perf_counter()
    response = await call_next(request)
    response.headers["X-Request-ID"] = request_id
    response.headers["X-Response-Time-ms"] = f"{(time.perf_counter() - started) * 1000:.2f}"
    return response


def _unavailable(exc: Exception) -> JSONResponse:
    return JSONResponse(
        status_code=503,
        content={
            "detail": str(exc),
            "hint": "Run `python -m spamshield.cli train` to create artifacts/model.joblib.",
        },
    )


@app.get("/", include_in_schema=False)
def dashboard() -> FileResponse:
    return FileResponse(TEMPLATE_DIR / "index.html")


@app.get("/health", response_model=HealthResponse, tags=["operations"])
def health() -> HealthResponse | JSONResponse:
    try:
        classifier = get_classifier()
    except (ModelUnavailableError, ValueError) as exc:
        return _unavailable(exc)
    metadata = classifier.metadata
    return HealthResponse(
        status="ok",
        model_loaded=True,
        model_name=metadata.get("model_name"),
        model_version=metadata.get("model_version"),
        threshold=metadata.get("threshold"),
        trained_at=metadata.get("trained_at"),
        dataset_rows=metadata.get("dataset", {}).get("rows"),
    )


@app.get("/model", response_model=ModelInfo, tags=["operations"])
def model_info() -> ModelInfo | JSONResponse:
    try:
        classifier = get_classifier()
    except (ModelUnavailableError, ValueError) as exc:
        return _unavailable(exc)
    metadata = classifier.metadata
    return ModelInfo(
        model_name=metadata["model_name"],
        model_version=metadata["model_version"],
        threshold=metadata["threshold"],
        dataset=metadata["dataset"],
        cv_results=metadata["cv_results"],
        test_metrics=metadata["test_metrics"],
        test_metrics_at_default_threshold=metadata["test_metrics_at_0.5"],
        trained_at=metadata.get("trained_at"),
        artifact_version=metadata.get("artifact_version"),
    )


@app.post("/predict", response_model=PredictionResponse, tags=["classification"])
def predict(payload: MessageRequest, request: Request) -> PredictionResponse | JSONResponse:
    started = time.perf_counter()
    try:
        classifier = get_classifier()
        result = classifier.predict(payload.message, payload.threshold)
    except (ModelUnavailableError, ValueError) as exc:
        return _unavailable(exc)
    return PredictionResponse(
        **result,
        request_id=request.state.request_id,
        latency_ms=round((time.perf_counter() - started) * 1000, 2),
    )


@app.post("/predict/batch", response_model=BatchResponse, tags=["classification"])
def predict_batch(payload: BatchRequest, request: Request) -> BatchResponse | JSONResponse:
    started = time.perf_counter()
    try:
        classifier = get_classifier()
        results = [Prediction(**classifier.predict(text, payload.threshold)) for text in payload.messages]
    except (ModelUnavailableError, ValueError) as exc:
        return _unavailable(exc)
    return BatchResponse(
        count=len(results),
        spam=sum(item.label == "spam" for item in results),
        ham=sum(item.label == "ham" for item in results),
        latency_ms=round((time.perf_counter() - started) * 1000, 2),
        request_id=request.state.request_id,
        results=results,
    )
