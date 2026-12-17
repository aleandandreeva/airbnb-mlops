from io import BytesIO
from unittest.mock import Mock

import pandas as pd

from train import load_data, prepare_data, FEATURES


def test_load_data(sample_data, monkeypatch):
    csv_data = sample_data.to_csv(index=False).encode("utf-8")

    mock_s3 = Mock()
    mock_s3.get_object.return_value = {
        "Body": BytesIO(csv_data)
    }

    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test_key")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test_secret")

    monkeypatch.setattr(
        "train.boto3.client",
        Mock(return_value=mock_s3)
    )

    df = load_data("test-bucket", "test.csv")

    assert df.shape == sample_data.shape
    assert list(df.columns) == list(sample_data.columns)
    assert pd.api.types.is_string_dtype(df["listing_id"])

    mock_s3.get_object.assert_called_once_with(
        Bucket="test-bucket",
        Key="test.csv"
    )


def test_prepare_data(sample_data):
    X, y, groups = prepare_data(sample_data)

    assert len(X) == 6
    assert len(y) == 6
    assert len(groups) == 6
    assert list(X.columns) == FEATURES
    assert "price" not in X.columns
    assert "listing_id" not in X.columns
    assert groups.nunique() == 6
    assert y.notna().all()
    assert pd.api.types.is_numeric_dtype(y)
