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

from sklearn import set_config
set_config(transform_output="pandas")

def find_path(folder: str, root: str):
    """Return the path of the .joblib or .keras file that exists for this root."""
    bucket = storage.Client().bucket(os.environ['BUCKET_NAME'])
    for ext in (".joblib", ".keras", ".csv"):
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
    if(os.environ['MODEL_SOURCE'] == "gcs"):
        if not os.path.exists(encoder_path):
            download_blob(os.environ['BUCKET_NAME'], encoder_path, encoder_path)
    if encoder_path.endswith(".keras"):
        return models.load_model(encoder_path)
    model = joblib.load(encoder_path)
    return model

def load_test_data(test_data_path: str) -> pd.DataFrame:
    """Load test data from the specified file path and returns a dataframe."""
    path = find_path("rawdata/df_test", test_data_path)
    if(os.environ['MODEL_SOURCE'] == "gcs"):
        if not os.path.exists(path):
            #create the directory if it doesn't exist
            os.makedirs(os.path.dirname(path), exist_ok=True)
            download_blob(os.environ['BUCKET_NAME'], path, path)
    return pd.read_csv(path)

def predict(model, data):
    """Make predictions using the loaded model and input data."""
    predictions = model.predict(data)
    return predictions
