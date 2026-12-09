"""
FastAPI application for serving the virus-radar model.
"""

import os
import pandas as pd
from fastapi import FastAPI
from keras.utils import pad_sequences
from virus_radar_ai.predict import load_model, load_encoder, predict, find_path, load_test_data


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

@app.get("/prediction")
def best_predict(sequence: str):
    """Endpoint to get a prediction from our best model."""

    MODEL_PATH = 'modelknn_eps0.05_k5_splitcustom_'

    model_path = find_path("models", MODEL_PATH)
    encoder_path = find_path("encoders", MODEL_PATH)
    model = load_model(model_path)

    if model_path.endswith(".keras"):
        encoder = load_encoder(encoder_path)
        data = encoder.transform(pd.DataFrame({'sequence': [sequence]})).drop(columns='sequence').values[0]
        data = pad_sequences(data, maxlen=1000, dtype= 'float32', padding= 'post', value= -1000)
        prediction_prob = predict(model, data)[0][0]
    else:
        encoder = load_encoder(encoder_path)
        data = encoder.transform(pd.Series({'sequence': sequence}))

        prediction_prob = predict(model, data)[0]

    if prediction_prob > 0.5 :
        prediction = 1
    else:
        prediction = 0

    return {
        "pathogenicity": prediction
    }

@app.get("/random_sequence")
def get_random_sequence(pathogenicity: int = None):
    """
    Endpoint to get a random sequence from the test data.
    If pathogenicity is specified, it filters the sequences by that label.
    """

    DF_TEST_PATH = 'df_test_0.05_k8'

    df_test = load_test_data(DF_TEST_PATH)
    if pathogenicity is not None:
        df_test = df_test[df_test['label'] == pathogenicity]
    else:
        df_test = df_test[df_test['label'].isin([0, 1])]
    random_sequence = df_test.sample(n=1)['sequence'].values[0]

    return {
        "sequence": random_sequence
    }
