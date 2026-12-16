import numpy as np
from fastapi.testclient import TestClient

from lab10.src.app import app


def test_health_and_prediction():
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["model_loaded"] is True

        response = client.post(
            "/predict",
            json={"image": np.zeros((28, 28), dtype=float).tolist()},
        )
        assert response.status_code == 200
        body = response.json()
        assert 0 <= body["prediction"] <= 9
        assert len(body["probabilities"]) == 10
        assert abs(sum(body["probabilities"]) - 1.0) < 1e-5
        assert 0.0 <= body["confidence"] <= 1.0


def test_invalid_shape_returns_400():
    with TestClient(app) as client:
        response = client.post("/predict", json={"image": [[0.0] * 27] * 28})
        assert response.status_code == 400
        assert "shape" in response.json()["detail"]


def test_invalid_range_returns_400():
    image = np.zeros((28, 28), dtype=float)
    image[0, 0] = 2.0
    with TestClient(app) as client:
        response = client.post("/predict", json={"image": image.tolist()})
        assert response.status_code == 400
        assert "range" in response.json()["detail"]
