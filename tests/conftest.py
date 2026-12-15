"""Shared test fixtures: a small but real trained model bundle."""

from __future__ import annotations

import csv
import os
from pathlib import Path

import pytest

from spamshield import inference
from spamshield.train import train

HAM = [
    "Hey, are we still meeting for lunch tomorrow?",
    "I will send the report after the meeting ends.",
    "Can you call me when you get home tonight?",
    "Dinner was great, thanks for coming over.",
    "The train is delayed by ten minutes, see you soon.",
    "Please review the attached notes before Friday.",
    "We are going to the park this weekend, want to join?",
    "Mom asked about your birthday plans, reply when free.",
    "That movie was really good, lets watch the sequel.",
    "Thanks for the update, I will check the document.",
]

SPAM = [
    "Congratulations! You won a free prize. Call 09001234567 now.",
    "URGENT: click http://example.com to claim your cash reward.",
    "Free gift card worth $1000, text WIN to 88888 now.",
    "Your account will be closed, verify at www.verify-bank.example.com.",
    "You have won a lottery! Claim your money today.",
    "Limited offer: cheap loans with no documents, call now.",
    "Click here to win a free iPhone, act now!!!",
    "Congratulations winner, claim your prize of $5000.",
    "Earn cash fast from home, visit our website now.",
    "Your number has won a free holiday, call 09009998888.",
]


@pytest.fixture(scope="session")
def trained_model(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Train once on a tiny balanced dataset and expose the artifact path."""
    root = tmp_path_factory.mktemp("spamshield")
    data_path = root / "tiny.csv"
    with data_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["label", "message"])
        writer.writerows([("ham", text) for text in HAM] + [("spam", text) for text in SPAM])

    model_path = root / "model.joblib"
    train(
        data_path=data_path,
        model_path=model_path,
        metrics_path=root / "metrics.json",
        test_size=0.25,
        folds=3,
        min_df=1,
        download=False,
        verbose=False,
    )

    previous = os.environ.get("SPAMSHIELD_MODEL_PATH")
    os.environ["SPAMSHIELD_MODEL_PATH"] = str(model_path)
    inference._cache.clear()
    yield model_path
    inference._cache.clear()
    if previous is None:
        os.environ.pop("SPAMSHIELD_MODEL_PATH", None)
    else:
        os.environ["SPAMSHIELD_MODEL_PATH"] = previous
