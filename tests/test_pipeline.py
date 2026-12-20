import os
import sys
import importlib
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


def test_pipeline_transformations_and_predictions(train_module):

    X = pd.DataFrame({
        "latitude": [51.5, None, 51.7, 51.8, 51.6, 51.4],
        "longitude": [-0.1, -0.2, None, -0.3, -0.4, -0.5],

        "neighbourhood_cleansed": [
            "Westminster", "Camden", None,
            "Westminster", "Camden", "Greenwich"
        ],

        "property_type": [
            "Apartment", "House", "Apartment",
            None, "House", "Apartment"
        ],

        "room_type": [
            "Private room", "Entire home",
            "Private room", "Shared room",
            None, "Entire home"
        ]
    })

    y = pd.Series([50, 70, 80, 60, 90, 55])

    numeric_columns = ["latitude", "longitude"]

    model = train_module.pipeline(numeric_columns)

    model.fit(X, y)

    numeric_imputer = (model.named_steps["prepare"].named_transformers_["numbers"].named_steps["fill"])

    assert numeric_imputer.statistics_ == pytest.approx([51.6, -0.3])

    categorical_pipeline = (model.named_steps["prepare"].named_transformers_["category"])
    categorical_imputer = categorical_pipeline.named_steps["fill"]

    assert list(categorical_imputer.statistics_) == ["missing", "missing", "missing"]

    encoder = categorical_pipeline.named_steps["encode"]

    for categories in encoder.categories_:
        assert "missing" in categories

    X_transformed = model.named_steps["prepare"].transform(X)

    assert X_transformed.shape[0] == len(X)

    expected_features = (len(numeric_columns) + sum(len(categories) for categories in encoder.categories_))

    assert X_transformed.shape[1] == expected_features
    assert np.isfinite(X_transformed).all()

    numeric_transformed = X_transformed[:, :len(numeric_columns)]

    assert numeric_transformed.mean(axis=0) == pytest.approx([0, 0], abs=1e-7)
    assert numeric_transformed.std(axis=0) == pytest.approx([1, 1], abs=1e-7)

    predictions = model.predict(X)

    assert len(predictions) == len(X)
    assert len(predictions) == 6
    assert np.isfinite(predictions).all()
