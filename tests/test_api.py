import sys
import importlib
from pathlib import Path

import pytest
from fastapi.testclient import TestClient


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "05_docker_api"))


class DummyModel:
    def predict(self, features):
        return [123.456]


@pytest.fixture
def client(monkeypatch, tmp_path):
    model_path = tmp_path / "model.pkl"
    model_path.write_bytes(b"fake model")

    monkeypatch.setenv("MODEL_PATH", str(model_path))

    if "app" in sys.modules:
        app_module = importlib.reload(sys.modules["app"])
    else:
        app_module = importlib.import_module("app")

    monkeypatch.setattr(
        app_module.pickle,
        "load",
        lambda file: DummyModel()
    )

    with TestClient(app_module.app) as test_client:
        yield test_client


def test_predict_endpoint(client):
    payload = {
        "latitude": 51.5072,
        "longitude": -0.1276,
        "accommodates": 2,
        "neighbourhood_cleansed": "Westminster",
        "property_type": "Apartment",
        "room_type": "Entire home/apt"
    }

    response = client.post("/predict", json=payload)

    assert response.status_code == 200
    assert response.json() == {
        "price": 123.46,
        "model_version": "airbnb-01"
    }


def test_predict_invalid_input(client):
    payload = {
        "latitude": 51.5072,
        "longitude": -0.1276,
        "accommodates": 0,
        "neighbourhood_cleansed": "Westminster",
        "property_type": "Apartment",
        "room_type": "Entire home/apt"
    }

    response = client.post("/predict", json=payload)

    assert response.status_code == 422
