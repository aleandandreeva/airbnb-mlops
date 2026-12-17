import numpy as np
from sklearn.pipeline import Pipeline


def test_pipeline_transform(trained_pipeline):
    pipeline, X = trained_pipeline

    assert isinstance(pipeline, Pipeline)

    transformed = pipeline.named_steps["preprocessor"].transform(X)

    assert transformed.shape[0] == len(X)
    assert transformed.shape[1] > 0
    assert np.isfinite(transformed).all()


def test_pipeline_predict(trained_pipeline):
    pipeline, X = trained_pipeline

    predictions = pipeline.predict(X)

    assert predictions.shape == (len(X),)
    assert np.isfinite(predictions).all()


def test_pipeline_unknown_category(trained_pipeline):
    pipeline, X = trained_pipeline

    new_data = X.iloc[[0]].copy()
    new_data["property_type"] = "Unknown property"
    new_data["bathrooms"] = np.nan

    predictions = pipeline.predict(new_data)

    assert predictions.shape == (1,)
    assert np.isfinite(predictions).all()
