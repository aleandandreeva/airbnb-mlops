import numpy as np
import pandas as pd
import pytest

from train import prepare_data, create_pipeline


@pytest.fixture
def sample_data():
    df = pd.DataFrame({
        "listing_id": ["1", "2", "3", "4", "5", "6"],
        "latitude": [51.50, 51.51, 51.52, 51.53, 51.54, 51.55],
        "longitude": [-0.12, -0.13, -0.14, -0.15, -0.16, -0.17],
        "accommodates": [2, 4, 2, 3, 4, 1],
        "bathrooms": [1, 2, np.nan, 1, 2, 1],
        "bedrooms": [1, 2, 1, np.nan, 2, 1],
        "beds": [1, 2, 1, 2, 3, 1],
        "minimum_nights": [2, 3, 1, 2, 3, 1],
        "neighbourhood_cleansed": [
            "Westminster", "Camden", "Camden",
            "Westminster", "Hackney", "Hackney"
        ],
        "property_type": [
            "Entire rental unit", "Entire rental unit",
            "Private room", "Entire rental unit",
            "Entire rental unit", "Private room"
        ],
        "room_type": [
            "Entire home/apt", "Entire home/apt",
            "Private room", "Entire home/apt",
            "Entire home/apt", "Private room"
        ],
        "price": [150, 250, 80, 180, 220, 70]
    })

    return pd.concat([df, df.iloc[[0]]], ignore_index=True)


@pytest.fixture
def trained_pipeline(sample_data):
    X, y, _ = prepare_data(sample_data)

    pipeline = create_pipeline(
        n_estimators=5,
        min_samples_leaf=1
    )

    pipeline.fit(X, y)

    return pipeline, X
