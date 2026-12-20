import os
import sys
import io
import importlib
from pathlib import Path

import pandas as pd
import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "04_docker_batch"))


CSV_DATA = """latitude,longitude,room_type,price
51.5,-0.1,Private room,50
51.6,-0.2,Entire home,100
51.4,-0.3,Private room,70
"""


class MockS3:
    def get_object(self, Bucket, Key):
        assert Bucket == "test-bucket"
        assert Key == "test/data.csv"

        return {
            "Body": io.BytesIO(CSV_DATA.encode("utf-8"))
        }


def mock_boto3_client(service_name, **kwargs):
    assert service_name == "s3"
    assert kwargs["endpoint_url"] == "https://test-s3.example.com"

    return MockS3()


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


def test_read_s3_csv(train_module, monkeypatch):
    monkeypatch.setattr(
        train_module.boto3,
        "client",
        mock_boto3_client
    )

    df = train_module.read_s3_csv()

    assert isinstance(df, pd.DataFrame)
    assert df.shape == (3, 4)

    assert list(df.columns) == [
        "latitude",
        "longitude",
        "room_type",
        "price"
    ]

    assert df["price"].tolist() == [50, 100, 70]
    assert df["room_type"].tolist() == [
        "Private room",
        "Entire home",
        "Private room"
    ]
