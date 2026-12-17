import pickle

import numpy as np

from train import save_model


def test_pickle_roundtrip(trained_pipeline, tmp_path):
    pipeline, X = trained_pipeline

    original_predictions = pipeline.predict(X)

    model_path = tmp_path / "model.pkl"

    save_model(pipeline, model_path)

    assert model_path.exists()
    assert model_path.stat().st_size > 0

    with open(model_path, "rb") as file:
        loaded_pipeline = pickle.load(file)

    loaded_predictions = loaded_pipeline.predict(X)

    np.testing.assert_allclose(
        original_predictions,
        loaded_predictions,
        rtol=1e-10,
        atol=1e-10
    )
