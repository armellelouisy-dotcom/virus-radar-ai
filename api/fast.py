"""
FastAPI application for serving the virus-radar model.
"""

import os
from fastapi import FastAPI
from virus_radar_ai.predict import load_model, predict

# FastAPI instance
app = FastAPI()

# Root endpoint
@app.get("/")
def root():
    """Root endpoint returning a greeting to Agathe."""
    return {"greeting": "Hello Agathe!"}

@app.get("/baseline/predict")
def root():
    """Root endpoint returning the baseline model (naivebayes with 3-mers trained on HF splits)"""
    sequences = "ATGCGTACGTTAGCCGATCGATTACGCGTACGTAGCTAGC"
    model = load_model(os.environ["MODEL_PATH"])
    y_pred = predict(model, sequences)
    return {"Pathogenicity": y_pred[0]}
