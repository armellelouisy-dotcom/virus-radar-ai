"""
This module loads a trained machine learning model and makes predictions on new data.
"""

# Import necessary libraries
import pandas as pd
import joblib
from keras import models
import os
from google.cloud import storage
from virus_radar_ai.cloud_utils import download_blob
import ipdb

from sklearn import set_config
set_config(transform_output="pandas")

def find_path(folder: str, root: str):
    """Return the path of the .joblib or .keras file that exists for this root."""
    bucket = storage.Client().bucket(os.environ['BUCKET_NAME'])
    for ext in (".joblib", ".keras"):
        path = f"{folder}/{root}{ext}"
        if bucket.blob(path).exists():
            return path

def load_model(model_path: str):
    """Load a trained model from the specified file path."""
    if(os.environ['MODEL_SOURCE'] == "gcs"):
        if not os.path.exists(model_path):
            download_blob(os.environ['BUCKET_NAME'], model_path, model_path)
    if model_path.endswith(".keras"):
        return models.load_model(model_path)
    model = joblib.load(model_path)
    return model

def load_encoder(encoder_path: str):
    """Load a trained encoder from the specified file path."""
    path = find_path("encoders", encoder_path)
    if(os.environ['MODEL_SOURCE'] == "gcs"):
        if not os.path.exists(path):
            download_blob(os.environ['BUCKET_NAME'], path, path)
    if path.endswith(".keras"):
        return models.load_model(path)
    model = joblib.load(path)
    return model

def predict(model, data):
    """Make predictions using the loaded model and input data."""
    predictions = model.predict(data)
    return predictions
