"""Request and response models for the REST API."""

from __future__ import annotations

from typing import Annotated, Any

from pydantic import BaseModel, Field


class MessageRequest(BaseModel):
    message: str = Field(min_length=1, max_length=10_000, description="Text to classify")
    threshold: float | None = Field(
        default=None, ge=0.0, le=1.0, description="Optional custom spam cutoff"
    )

    model_config = {
        "json_schema_extra": {
            "example": {
                "message": "Congratulations! You won a free prize. Call 09001234567 now.",
                "threshold": None,
            }
        }
    }


class BatchRequest(BaseModel):
    messages: Annotated[list[str], Field(min_length=1, max_length=100)] = Field(
        description="Between 1 and 100 messages"
    )
    threshold: float | None = Field(default=None, ge=0.0, le=1.0)


class Prediction(BaseModel):
    label: str
    spam_score: float
    confidence: float
    risk: str
    threshold: float
    normalized_text: str
    signals: dict[str, float]
    explanation: list[dict[str, Any]]
    model_name: str
    model_version: str


class PredictionResponse(Prediction):
    request_id: str
    latency_ms: float


class BatchResponse(BaseModel):
    count: int
    spam: int
    ham: int
    latency_ms: float
    request_id: str
    results: list[Prediction]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_name: str | None
    model_version: str | None
    threshold: float | None
    trained_at: str | None
    dataset_rows: int | None


class ModelInfo(BaseModel):
    model_name: str
    model_version: str
    threshold: float
    dataset: dict[str, Any]
    cv_results: dict[str, Any]
    test_metrics: dict[str, Any]
    test_metrics_at_default_threshold: dict[str, Any]
    trained_at: str | None
    artifact_version: int | None
