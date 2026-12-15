import pytest

from spamshield.inference import ModelUnavailableError, SpamClassifier, get_classifier


def test_prediction_shape_and_explanation(trained_model):
    classifier = get_classifier()
    result = classifier.predict("Congratulations! You won a free prize. Call 09001234567 now.")

    assert set(result) >= {
        "label", "spam_score", "confidence", "risk", "threshold",
        "normalized_text", "signals", "explanation", "model_name", "model_version",
    }
    assert result["label"] in {"ham", "spam"}
    assert 0.0 <= result["spam_score"] <= 1.0
    assert result["risk"] in {"minimal", "low", "medium", "high"}
    assert isinstance(result["explanation"], list)
    assert "phonetoken" in result["normalized_text"]


def test_custom_threshold_changes_label(trained_model):
    classifier = get_classifier()
    text = "Hey, can we meet tomorrow at 5?"
    strict = classifier.predict(text, threshold=0.999)
    assert strict["label"] == "ham"
    assert strict["threshold"] == 0.999


def test_input_validation(trained_model):
    classifier = get_classifier()
    with pytest.raises(ValueError):
        classifier.predict("   ")
    with pytest.raises(ValueError):
        classifier.predict("x" * 10_001)


def test_missing_model_raises(tmp_path, monkeypatch):
    from spamshield import inference

    monkeypatch.setenv("SPAMSHIELD_MODEL_PATH", str(tmp_path / "missing.joblib"))
    inference._cache.clear()
    try:
        with pytest.raises(ModelUnavailableError):
            get_classifier()
        with pytest.raises(ValueError):
            SpamClassifier({"metadata_only": True})
    finally:
        inference._cache.clear()
