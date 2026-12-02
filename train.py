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


def main():
    load_dotenv()

    bucket = os.getenv("S3_BUCKET", "mlops26-course-bucket")
    key = os.getenv("S3_KEY", "prepared/listings.csv")
    model_path = Path(os.getenv("MODEL_PATH", "model.pkl"))

    # Загрузка данных
    print("Loading data from S3...")

    s3 = boto3.client(
        "s3",
        endpoint_url="https://storage.yandexcloud.net",
        region_name="ru-central1",
        aws_access_key_id=os.environ["AWS_ACCESS_KEY_ID"],
        aws_secret_access_key=os.environ["AWS_SECRET_ACCESS_KEY"]
    )

    response = s3.get_object(Bucket=bucket, Key=key)

    df = pd.read_csv(
        response["Body"],
        dtype={"listing_id": str}
    )

    print("Dataset shape:", df.shape)

    # Очистка данных
    df = df.drop_duplicates().copy()

    numeric_features = [
        "latitude",
        "longitude",
        "accommodates",
        "bathrooms",
        "bedrooms",
        "beds",
        "minimum_nights"
    ]

    categorical_features = [
        "neighbourhood_cleansed",
        "property_type",
        "room_type"
    ]

    features = numeric_features + categorical_features

    X = df[features]
    y = df["price"]

    # Разделение данных
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.2,
        random_state=42
    )

    train_idx, test_idx = next(
        splitter.split(X, y, groups=df["listing_id"])
    )

    X_train = X.iloc[train_idx]
    X_test = X.iloc[test_idx]

    y_train = y.iloc[train_idx]
    y_test = y.iloc[test_idx]

    # Предобработка
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                SimpleImputer(strategy="median"),
                numeric_features
            ),
            (
                "cat",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False
                ),
                categorical_features
            )
        ]
    )

    # Создание Pipeline
    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", RandomForestRegressor(
                n_estimators=100,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1
            ))
        ]
    )

    # Обучение
    print("Training model...")
    pipeline.fit(X_train, y_train)

    # Оценка качества
    y_pred = pipeline.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    print(f"MAE:  {mae:.2f}")
    print(f"RMSE: {rmse:.2f}")
    print(f"R2:   {r2:.4f}")

    # Сохранение модели
    model_path.parent.mkdir(parents=True, exist_ok=True)

    with open(model_path, "wb") as file:
        pickle.dump(pipeline, file)

    print(f"Model saved to: {model_path}")
    print("Training completed successfully!")


if __name__ == "__main__":
    main()
