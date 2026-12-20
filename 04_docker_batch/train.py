import argparse
import os
from pathlib import Path

import boto3
import pandas as pd
import numpy as np
from botocore.exceptions import BotoCoreError, ClientError

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, FunctionTransformer, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.base import clone
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

import pickle

S3_ACCESS_KEY=os.environ["S3_ACCESS_KEY"]
S3_KEY_ID=os.environ["S3_KEY_ID"]
S3_REGION=os.environ["S3_REGION"]
S3_ENDPOINT_URL = os.environ["S3_ENDPOINT_URL"]
S3_BUCKET = os.environ["S3_BUCKET"]
S3_KEY = os.environ["S3_KEY"]

CATEGORY_COLUMNS = ["neighbourhood_cleansed", "property_type", "room_type"]
DROP_COLUMNS = ["listing_id", "snapshot_date", "price"]

# OUTPUT_DIR = Path("/04_docker_batch/artifacts")
OUTPUT_DIR = Path(__file__).resolve().parent / "artifacts"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def read_s3_csv():
    s3 = boto3.client(
        "s3",
        endpoint_url=S3_ENDPOINT_URL,
        aws_access_key_id=S3_KEY_ID,
        aws_secret_access_key=S3_ACCESS_KEY,
        region_name=S3_REGION,
    )
    return pd.read_csv(s3.get_object(Bucket=S3_BUCKET, Key=S3_KEY)["Body"])


def pipeline(numeric_columns):
    
    numeric_pipeline = Pipeline([
        ("fill", SimpleImputer(strategy="median")),
        ("scale", StandardScaler())
    ])
    
    categorical_pipeline = Pipeline([
        ("fill", SimpleImputer(strategy="constant", fill_value="missing")),
        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])
    
    preprocessor = ColumnTransformer([
        ("numbers", numeric_pipeline, numeric_columns),
        ("category", categorical_pipeline, CATEGORY_COLUMNS)
    ], remainder="drop")
    
    model = Pipeline([
        ("prepare", clone(preprocessor)),
        ("model", Ridge())
    ])
    
    return model


def model_metrics(model, X, y):
    predictions = model.predict(X)

    return {
        "MAE": mean_absolute_error(y, predictions),
        "RMSE": root_mean_squared_error(y, predictions),
        "R2": r2_score(y, predictions)
    }


def main():
    df = read_s3_csv()

    X = df.drop(columns=DROP_COLUMNS)
    y = df["price"]
    
    X_train, X_rest, y_train, y_rest = train_test_split(X, y, test_size=0.4, random_state=42)
    X_val, X_test, y_val, y_test = train_test_split(X_rest, y_rest, test_size=0.5, random_state=42)
    
    numeric_columns = [column for column in X.columns if column not in CATEGORY_COLUMNS]
    
    model = pipeline(numeric_columns)
    model.fit(X_train, y_train)

    with (OUTPUT_DIR / "model.pkl").open("wb") as file:
        pickle.dump(model, file)

    results = pd.DataFrame({
        "Ridge": model_metrics(model, X_val, y_val)
    }).T
    
    print(results.round(2))

if __name__ == "__main__":
    main()