from fastapi.testclient import TestClient

from app.main import app


def test_dashboard_and_docs(trained_model):
    with TestClient(app) as client:
        assert client.get("/").status_code == 200
        assert client.get("/docs").status_code == 200
        assert client.get("/static/app.js").status_code == 200


def test_health_and_model_info(trained_model):
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"
        assert health.json()["model_loaded"] is True

        info = client.get("/model")
        assert info.status_code == 200
        assert info.json()["model_name"]
        assert 0 <= info.json()["test_metrics"]["f1"] <= 1


def test_predict_single(trained_model):
    with TestClient(app) as client:
        response = client.post("/predict", json={"message": "Congratulations! You won a free prize. Call now."})
        assert response.status_code == 200
        body = response.json()
        assert body["label"] in {"ham", "spam"}
        assert 0 <= body["spam_score"] <= 1
        assert len(body["signals"]) > 0
        assert "X-Request-ID" in response.headers
        assert "X-Response-Time-ms" in response.headers


def test_predict_validation(trained_model):
    with TestClient(app) as client:
        assert client.post("/predict", json={"message": ""}).status_code == 422
        assert client.post("/predict", json={"message": "x", "threshold": 1.5}).status_code == 422
        assert client.post("/predict/batch", json={"messages": []}).status_code == 422


def test_predict_batch(trained_model):
    with TestClient(app) as client:
        response = client.post(
            "/predict/batch",
            json={"messages": ["Hey, lunch tomorrow?", "URGENT! Free cash, click here now!!!"]},
        )
        assert response.status_code == 200
        body = response.json()
        assert body["count"] == 2
        assert body["spam"] + body["ham"] == 2
        assert len(body["results"]) == 2
