"""
FastAPI application for serving the virus-radar model.
"""

import os
import ipdb
import pandas as pd
from fastapi import FastAPI
from virus_radar_ai.predict import load_model, load_encoder, predict

# FastAPI instance
app = FastAPI()

# Root endpoint
@app.get("/")
def root():
    """Root endpoint returning a greeting to Agathe."""
    return {"greeting": "Hello Agathe!"}

@app.get("/predict")
def predict_endpoint(
    model_path: str,
    sequence: str,
):
    """Endpoint to get predictions from the model."""
    model = load_model(model_path)
    encoder = load_encoder(model_path.replace("models", "encoders"))

    if(model_path.endswith(".joblib")):
        sequence = encoder.transform(pd.Series(sequence))

    prediction = predict(
        model, sequence
    )

    return {
        "pathogenicity": int(prediction[0])
    }
