"""Model loading, prediction and feature-level explanations."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from .features import normalize_text, pretty_feature, signals_as_dict
from .train import MODEL_PATH
from .train import train as train_model


class ModelUnavailableError(RuntimeError):
    """Raised when no trained model bundle can be found."""


def resolve_model_path() -> Path:
    override = os.getenv("SPAMSHIELD_MODEL_PATH")
    return Path(override).expanduser() if override else MODEL_PATH


class SpamClassifier:
    """Thin inference wrapper around a saved training pipeline."""

    def __init__(self, bundle: dict[str, Any], path: Path | None = None) -> None:
        if "pipeline" not in bundle:
            raise ValueError("Model bundle is missing its 'pipeline' entry.")
        self.bundle = bundle
        self.path = path
        self.pipeline = bundle["pipeline"]
        self.threshold = float(bundle.get("threshold", 0.5))
        self.model_version = str(bundle.get("model_version", "unknown"))
        self.model_name = str(bundle.get("model_name", "unknown"))

    @classmethod
    def load(cls, path: Path) -> SpamClassifier:
        if not path.exists():
            raise ModelUnavailableError(
                f"No model at {path}. Run `python -m spamshield.cli train` first."
            )
        return cls(joblib.load(path), path=path)

    @property
    def metadata(self) -> dict[str, Any]:
        return {
            key: value
            for key, value in self.bundle.items()
            if key not in {"pipeline"}
        }

    @staticmethod
    def _risk(score: float) -> str:
        if score >= 0.85:
            return "high"
        if score >= 0.60:
            return "medium"
        if score >= 0.30:
            return "low"
        return "minimal"

    def _explain(self, features: Any, label: str) -> list[dict[str, Any]]:
        """Linear-model attribution: coefficient * feature value."""
        estimator = self.pipeline.named_steps["clf"]
        extractor = self.pipeline.named_steps["features"]
        values = features.toarray()[0]

        if hasattr(estimator, "coef_"):
            weights = np.asarray(estimator.coef_[0], dtype=float) * values
        elif hasattr(estimator, "feature_log_prob_"):
            logs = estimator.feature_log_prob_[1] - estimator.feature_log_prob_[0]
            weights = np.asarray(logs, dtype=float) * values
        else:
            return []

        names = extractor.get_feature_names_out()
        nonzero = np.flatnonzero(np.abs(weights) >= 0.01)
        if nonzero.size == 0:
            return []

        ordered = nonzero[np.argsort(weights[nonzero])]
        strongest_ham = ordered[:5]
        strongest_spam = ordered[-5:][::-1]
        if label == "spam":
            indices = list(strongest_spam) + list(strongest_ham)[:3]
        else:
            indices = list(strongest_ham) + list(strongest_spam)[:3]
        result = []
        for index in indices:
            label = pretty_feature(str(names[index]))
            result.append(
                {
                    "feature": label,
                    "weight": round(float(weights[index]), 4),
                    "direction": "spam" if weights[index] > 0 else "ham",
                }
            )
        return result

    def predict(self, text: str, threshold: float | None = None) -> dict[str, Any]:
        """Classify one message and return score, signals and explanations."""
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Message must be a non-empty string.")
        if len(text) > 10_000:
            raise ValueError("Message is too long (10,000 character limit).")

        cutoff = self.threshold if threshold is None else float(threshold)
        features = self.pipeline[:-1].transform([text])
        probabilities = self.pipeline.named_steps["clf"].predict_proba(features)[0]
        spam_score = float(probabilities[1])
        is_spam = spam_score >= cutoff

        return {
            "label": "spam" if is_spam else "ham",
            "spam_score": round(spam_score, 4),
            "confidence": round(max(spam_score, 1 - spam_score), 4),
            "risk": self._risk(spam_score),
            "threshold": round(cutoff, 4),
            "normalized_text": normalize_text(text),
            "signals": signals_as_dict(text),
            "explanation": self._explain(features, "spam" if is_spam else "ham"),
            "model_name": self.model_name,
            "model_version": self.model_version,
        }


_cache: dict[tuple[str, float], SpamClassifier] = {}


def get_classifier(path: Path | None = None) -> SpamClassifier:
    """Load (and cache) the model, reloading automatically if the file changes.

    On a fresh clone the default artifact is absent, so it is trained once from
    the bundled dataset. An explicitly configured path never triggers training.
    """
    model_path = path or resolve_model_path()
    if not model_path.exists() and path is None and os.getenv("SPAMSHIELD_MODEL_PATH") is None:
        try:
            train_model(model_path=model_path, verbose=False)
        except Exception as exc:  # pragma: no cover - depends on local dataset
            raise ModelUnavailableError(f"Could not train a model automatically: {exc}") from exc
    stat = model_path.stat() if model_path.exists() else None
    key = (str(model_path), stat.st_mtime if stat else 0.0)
    if key not in _cache:
        _cache.clear()
        _cache[key] = SpamClassifier.load(model_path)
    return _cache[key]
