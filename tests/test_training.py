import json

from conftest import HAM, SPAM  # noqa: F401 - fixture module is importable from tests/

from spamshield.train import load_dataset, tune_threshold


def test_tune_threshold_handles_flat_scores():
    assert tune_threshold([0, 1, 0, 1], [0.4, 0.6, 0.4, 0.6]) in (0.4, 0.5, 0.6)


def test_trained_bundle_is_persisted(trained_model):
    import joblib

    bundle = joblib.load(trained_model)
    assert bundle["artifact_version"] == 1
    assert bundle["dataset"]["rows"] == len(HAM) + len(SPAM)
    assert set(bundle["cv_results"]) >= {"Logistic Regression", "Multinomial Naive Bayes"}
    assert 0 <= bundle["test_metrics"]["f1"] <= 1
    assert 0 < bundle["threshold"] < 1

    metrics_file = trained_model.with_name("metrics.json")
    report = json.loads(metrics_file.read_text())
    assert "pipeline" not in report
    assert report["model_name"] == bundle["model_name"]


def test_load_dataset_validation(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("foo,bar\n1,2\n", encoding="utf-8")
    try:
        load_dataset(path, download=False)
    except ValueError as exc:
        assert "label" in str(exc)
    else:
        raise AssertionError("Invalid dataset should be rejected")
