from unittest.mock import Mock

import numpy as np
import pytest
from fastapi.testclient import TestClient

import api


@pytest.fixture
def client(monkeypatch, tmp_path):
    mock_model = Mock()
    mock_model.predict.return_value = np.array([150.0])

    model_path = tmp_path / "model.pkl"
    model_path.touch()

    monkeypatch.setattr(api, "MODEL_PATH", str(model_path))
    monkeypatch.setattr(
        api.pickle,
        "load",
        Mock(return_value=mock_model)
    )

    with TestClient(api.app) as test_client:
        yield test_client


def test_health(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_predict(client):
    payload = {
        "latitude": 51.5074,
        "longitude": -0.1278,
        "accommodates": 2,
        "bathrooms": 1,
        "bedrooms": 1,
        "beds": 1,
        "minimum_nights": 2,
        "neighbourhood_cleansed": "Westminster",
        "property_type": "Entire rental unit",
        "room_type": "Entire home/apt"
    }

    response = client.post("/predict", json=payload)

    assert response.status_code == 200
    assert response.json() == {"prediction": 150.0}


def test_predict_invalid_input(client):
    response = client.post("/predict", json={})

    assert response.status_code == 422
