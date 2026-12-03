import os
import pickle
from contextlib import asynccontextmanager

import numpy as np
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel


MODEL_PATH = os.getenv("MODEL_PATH", "model.pkl")


@asynccontextmanager
async def lifespan(app: FastAPI):
    with open(MODEL_PATH, "rb") as file:
        app.state.model = pickle.load(file)

    print(f"Model loaded from {MODEL_PATH}")
    yield


app = FastAPI(
    title="Airbnb Price Prediction API",
    description="Prediction of Airbnb listing prices",
    version="1.0.0",
    lifespan=lifespan,
)


class ListingFeatures(BaseModel):
    latitude: float
    longitude: float
    accommodates: int
    bathrooms: float | None = None
    bedrooms: float | None = None
    beds: float | None = None
    minimum_nights: float | None = None
    neighbourhood_cleansed: str
    property_type: str
    room_type: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(features: ListingFeatures):
    data = pd.DataFrame([features.model_dump()])
    data = data.replace({None: np.nan})

    prediction = app.state.model.predict(data)[0]

    return {"prediction": float(prediction)}
