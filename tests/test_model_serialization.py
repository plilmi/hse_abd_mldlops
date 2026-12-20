import sys
import importlib
import pickle
from pathlib import Path

import pandas as pd
import numpy as np
import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "04_docker_batch"))


@pytest.fixture
def train_module(monkeypatch):
    monkeypatch.setenv("S3_ACCESS_KEY", "test_access_key")
    monkeypatch.setenv("S3_KEY_ID", "test_key_id")
    monkeypatch.setenv("S3_REGION", "ru-central1")
    monkeypatch.setenv("S3_ENDPOINT_URL", "https://test-s3.example.com")
    monkeypatch.setenv("S3_BUCKET", "test-bucket")
    monkeypatch.setenv("S3_KEY", "test/data.csv")

    import train
    importlib.reload(train)

    return train


def test_pipeline_save_and_load(train_module, tmp_path):
    X = pd.DataFrame({
        "latitude": [51.5, 51.6, 51.7, 51.8, 51.4, 51.3],
        "longitude": [-0.1, -0.2, -0.3, -0.4, -0.5, -0.6],
        "neighbourhood_cleansed": [
            "Westminster", "Camden", "Greenwich",
            "Westminster", "Camden", "Greenwich"
        ],
        "property_type": [
            "Apartment", "House", "Apartment",
            "House", "Apartment", "House"
        ],
        "room_type": [
            "Private room", "Entire home", "Shared room",
            "Private room", "Entire home", "Shared room"
        ]
    })

    y = pd.Series([50, 70, 80, 60, 90, 55])

    numeric_columns = ["latitude", "longitude"]

    model = train_module.pipeline(numeric_columns)
    model.fit(X, y)

    predictions_before = model.predict(X)

    model_path = tmp_path / "model.pkl"

    with open(model_path, "wb") as file:
        pickle.dump(model, file)

    assert model_path.exists()

    with open(model_path, "rb") as file:
        loaded_model = pickle.load(file)

    predictions_after = loaded_model.predict(X)

    np.testing.assert_allclose(
        predictions_before,
        predictions_after,
        rtol=1e-10,
        atol=1e-10
    )
