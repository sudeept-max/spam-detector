"""Dataset loading, model comparison, evaluation and artifact creation.

Usage:
    python -m spamshield.cli train

The saved artifact is a single joblib bundle containing the fitted sklearn
pipeline plus dataset, metric and version metadata. The API reads the same
bundle, which keeps training and serving in sync.
"""

from __future__ import annotations

import argparse
import json
import os
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
    train_test_split,
)
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.pipeline import Pipeline

from . import __version__
from .features import SpamFeatureExtractor

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "sms_spam.csv"
MODEL_PATH = BASE_DIR / "artifacts" / "model.joblib"
METRICS_PATH = BASE_DIR / "artifacts" / "metrics.json"
DATASET_URL = (
    "https://raw.githubusercontent.com/justmarkham/"
    "pycon-2016-tutorial/master/data/sms.tsv"
)


def candidate_models() -> dict[str, Any]:
    """Models compared during training (all support predict_proba)."""
    # sklearn 1.10 renamed C to alpha; keep compatibility with older versions.
    version = tuple(int(part) for part in sklearn.__version__.split(".")[:2] if part.isdigit())
    regularization = {"alpha": 0.25} if version >= (1, 10) else {"C": 4.0}
    return {
        "Logistic Regression": LogisticRegression(
            **regularization, max_iter=2_000, class_weight="balanced", solver="lbfgs"
        ),
        "Multinomial Naive Bayes": MultinomialNB(alpha=0.3),
        "Complement Naive Bayes": ComplementNB(alpha=0.3),
    }


def download_dataset(destination: Path = DATA_PATH) -> Path:
    """Download the UCI SMS Spam Collection and store it as CSV."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(DATASET_URL, timeout=30) as response:
        raw = response.read().decode("utf-8")
    rows = [line.split("\t", 1) for line in raw.splitlines() if "\t" in line]
    frame = pd.DataFrame(rows, columns=["label", "message"])
    frame.to_csv(destination, index=False)
    return destination


def load_dataset(path: Path = DATA_PATH, download: bool = True) -> pd.DataFrame:
    """Load and validate a labeled CSV with ``label`` and ``message`` columns."""
    path = Path(path)
    if not path.exists() and download:
        download_dataset(path)
    frame = pd.read_csv(path, encoding="utf-8")
    frame.columns = [str(column).strip().lower() for column in frame.columns]
    if not {"label", "message"}.issubset(frame.columns):
        raise ValueError("Dataset must contain 'label' and 'message' columns.")

    frame["label"] = frame["label"].astype(str).str.strip().str.lower()
    frame["message"] = frame["message"].astype(str).str.strip()
    frame = frame[frame["label"].isin(["ham", "spam"])]
    frame = frame[frame["message"].str.len() > 0]
    frame = frame.drop_duplicates(subset="message").reset_index(drop=True)
    if frame.empty or frame["label"].nunique() != 2:
        raise ValueError("Dataset needs at least one ham and one spam message.")
    return frame


def make_pipeline(estimator: Any, min_df: int = 2) -> Pipeline:
    return Pipeline(
        [
            ("features", SpamFeatureExtractor(min_df=min_df)),
            ("clf", estimator),
        ]
    )


def _metric_dict(y_true: np.ndarray, y_pred: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, float]:
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    return {
        "threshold": round(float(threshold), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, scores)), 4),
        "pr_auc": round(float(average_precision_score(y_true, scores)), 4),
        "true_negative": int(matrix[0, 0]),
        "false_positive": int(matrix[0, 1]),
        "false_negative": int(matrix[1, 0]),
        "true_positive": int(matrix[1, 1]),
    }


def tune_threshold(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Pick a probability cutoff maximizing F1 on out-of-fold predictions."""
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    with np.errstate(divide="ignore", invalid="ignore"):
        f1_values = np.divide(
            2 * precision[:-1] * recall[:-1],
            precision[:-1] + recall[:-1],
            out=np.zeros_like(precision[:-1]),
            where=(precision[:-1] + recall[:-1]) > 0,
        )
    # Avoid extreme cutoffs that are unstable on new messages.
    allowed = (thresholds >= 0.15) & (thresholds <= 0.85)
    if not allowed.any():
        return 0.5
    index = int(np.argmax(np.where(allowed, f1_values, -1.0)))
    return round(float(thresholds[index]), 4)


def train(
    data_path: Path = DATA_PATH,
    model_path: Path = MODEL_PATH,
    metrics_path: Path = METRICS_PATH,
    test_size: float = 0.2,
    folds: int = 5,
    min_df: int = 2,
    download: bool = True,
    verbose: bool = True,
) -> dict[str, Any]:
    """Compare models with cross-validation, fit the winner and save a bundle."""
    frame = load_dataset(data_path, download=download)
    texts = frame["message"].tolist()
    labels = (frame["label"] == "spam").astype(int).to_numpy()

    X_train, X_test, y_train, y_test = train_test_split(
        texts,
        labels,
        test_size=test_size,
        random_state=42,
        stratify=labels,
    )
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=42)

    cv_results: dict[str, dict[str, float]] = {}
    for name, estimator in candidate_models().items():
        scores = cross_validate(
            make_pipeline(clone(estimator), min_df=min_df),
            X_train,
            y_train,
            cv=cv,
            scoring={"f1": "f1", "roc_auc": "roc_auc"},
            n_jobs=None,
        )
        cv_results[name] = {
            "f1_mean": round(float(np.mean(scores["test_f1"])), 4),
            "f1_std": round(float(np.std(scores["test_f1"])), 4),
            "roc_auc_mean": round(float(np.mean(scores["test_roc_auc"])), 4),
        }
        if verbose:
            print(f"  {name:<24} F1={cv_results[name]['f1_mean']:.4f} "
                  f"+/- {cv_results[name]['f1_std']:.4f}  "
                  f"ROC-AUC={cv_results[name]['roc_auc_mean']:.4f}")

    best_name = max(cv_results, key=lambda name: cv_results[name]["f1_mean"])
    winner = make_pipeline(clone(candidate_models()[best_name]), min_df=min_df)
    winner.fit(X_train, y_train)

    oof_scores = cross_val_predict(
        make_pipeline(clone(candidate_models()[best_name]), min_df=min_df),
        X_train,
        y_train,
        cv=cv,
        method="predict_proba",
    )[:, 1]
    threshold = tune_threshold(y_train, oof_scores)

    test_scores = winner.predict_proba(X_test)[:, 1]
    test_predictions = (test_scores >= threshold).astype(int)
    default_predictions = (test_scores >= 0.5).astype(int)

    bundle: dict[str, Any] = {
        "artifact_version": 1,
        "model_version": __version__,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model_name": best_name,
        "pipeline": winner,
        "threshold": threshold,
        "labels": {0: "ham", 1: "spam"},
        "dataset": {
            "name": "UCI SMS Spam Collection",
            "rows": int(len(frame)),
            "spam": int(labels.sum()),
            "ham": int((labels == 0).sum()),
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
        },
        "cv_results": cv_results,
        "test_metrics": _metric_dict(y_test, test_predictions, test_scores, threshold),
        "test_metrics_at_0.5": _metric_dict(y_test, default_predictions, test_scores, 0.5),
        "sklearn_version": __import__("sklearn").__version__,
        "python_version": os.sys.version.split()[0],
    }

    model_path = Path(model_path)
    metrics_path = Path(metrics_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, model_path)
    serializable = {key: value for key, value in bundle.items() if key != "pipeline"}
    metrics_path.write_text(json.dumps(serializable, indent=2) + "\n", encoding="utf-8")

    if verbose:
        metrics = bundle["test_metrics"]
        print(f"\nSelected model: {best_name}")
        print(f"Tuned threshold: {threshold:.4f}")
        print(f"Test F1={metrics['f1']:.4f}  precision={metrics['precision']:.4f}  "
              f"recall={metrics['recall']:.4f}  ROC-AUC={metrics['roc_auc']:.4f}")
        print(f"Saved model:  {model_path}")
        print(f"Saved report: {metrics_path}")
    return bundle


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate spam classifiers.")
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    parser.add_argument("--metrics", type=Path, default=METRICS_PATH)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--min-df", type=int, default=2)
    parser.add_argument("--no-download", action="store_true")
    args = parser.parse_args(argv)
    train(
        data_path=args.data,
        model_path=args.model,
        metrics_path=args.metrics,
        test_size=args.test_size,
        folds=args.folds,
        min_df=args.min_df,
        download=not args.no_download,
    )


if __name__ == "__main__":
    main()
