import os
import pickle
from pathlib import Path

import boto3
import numpy as np
import pandas as pd
from dotenv import load_dotenv

from sklearn.model_selection import GroupShuffleSplit
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


NUMERIC_FEATURES = [
    "latitude",
    "longitude",
    "accommodates",
    "bathrooms",
    "bedrooms",
    "beds",
    "minimum_nights"
]

CATEGORICAL_FEATURES = [
    "neighbourhood_cleansed",
    "property_type",
    "room_type"
]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def load_data(bucket, key):
    s3 = boto3.client(
        "s3",
        endpoint_url="https://storage.yandexcloud.net",
        region_name="ru-central1",
        aws_access_key_id=os.environ["AWS_ACCESS_KEY_ID"],
        aws_secret_access_key=os.environ["AWS_SECRET_ACCESS_KEY"]
    )

    response = s3.get_object(Bucket=bucket, Key=key)

    return pd.read_csv(
        response["Body"],
        dtype={"listing_id": str}
    )


def prepare_data(df):
    df = df.drop_duplicates().copy()

    X = df[FEATURES]
    y = df["price"]
    groups = df["listing_id"]

    return X, y, groups


def split_data(X, y, groups):
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.2,
        random_state=42
    )

    train_idx, test_idx = next(
        splitter.split(X, y, groups=groups)
    )

    return (
        X.iloc[train_idx],
        X.iloc[test_idx],
        y.iloc[train_idx],
        y.iloc[test_idx]
    )


def create_pipeline(n_estimators=100, min_samples_leaf=2):
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                SimpleImputer(strategy="median"),
                NUMERIC_FEATURES
            ),
            (
                "cat",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False
                ),
                CATEGORICAL_FEATURES
            )
        ]
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", RandomForestRegressor(
                n_estimators=n_estimators,
                min_samples_leaf=min_samples_leaf,
                random_state=42,
                n_jobs=-1
            ))
        ]
    )


def save_model(pipeline, model_path):
    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)

    with open(model_path, "wb") as file:
        pickle.dump(pipeline, file)


def main():
    load_dotenv()

    bucket = os.getenv("S3_BUCKET", "mlops26-course-bucket")
    key = os.getenv("S3_KEY", "prepared/listings.csv")
    model_path = Path(os.getenv("MODEL_PATH", "model.pkl"))

    print("Loading data from S3...")
    df = load_data(bucket, key)
    print("Dataset shape:", df.shape)

    X, y, groups = prepare_data(df)

    X_train, X_test, y_train, y_test = split_data(
        X, y, groups
    )

    pipeline = create_pipeline()

    print("Training model...")
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    print(f"MAE:  {mae:.2f}")
    print(f"RMSE: {rmse:.2f}")
    print(f"R2:   {r2:.4f}")

    save_model(pipeline, model_path)

    print(f"Model saved to: {model_path}")
    print("Training completed successfully!")


if __name__ == "__main__":
    main()
