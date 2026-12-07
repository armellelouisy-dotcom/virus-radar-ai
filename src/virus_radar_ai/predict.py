"""
This module loads a trained machine learning model and makes predictions on new data.
"""

# Import necessary libraries
import pandas as pd
import joblib
import os
from virus_radar_ai.cloud_utils import download_blob

from sklearn import set_config
set_config(transform_output="pandas")

def load_model(model_path: str):
    """Load a trained model from the specified file path."""
    if(os.environ['MODEL_SOURCE'] == "gcs"):
        if not os.path.exists(model_path):
            download_blob(os.environ['BUCKET_NAME'], model_path, model_path)
    model = joblib.load(model_path)
    return model

def load_encoder(encoder_path: str):
    """Load a trained encoder from the specified file path."""
    if(os.environ['MODEL_SOURCE'] == "gcs"):
        if not os.path.exists(encoder_path):
            download_blob(os.environ['BUCKET_NAME'], encoder_path, encoder_path)
    model = joblib.load(encoder_path)
    return model

def predict(model, data):
    """Make predictions using the loaded model and input data."""
    predictions = model.predict(data)
    return predictions
