"""
This module saves a trained model.
"""

import os
import joblib
import subprocess

def reorder_params(params, desired_order):
    """
    Returns the ordered list of parameters so that they can be string interpolated
    in the exact same sequence no matter the order in which the params were given
    """
    return {k: params[k] for k in desired_order if k in params}

def upload_model_to_bucket(local_path):
    remote_path = f"gs://{os.environ["BUCKET_NAME"]}/{local_path}"

    result = subprocess.run(
        ["gcloud", "storage", "cp", f"../{local_path}", remote_path],
        capture_output=True,
        text=True
    )

    if result.returncode != 0:
        raise RuntimeError("Google Cloud Storage upload failed")

def save_model(model, params, format):
    """
    Saves the model with a filename in the following order
    params = {
        "model": str,
        "eps": float,
        "k" : int,
        "split": "hf" | "custom" | "bad",
    }
    """
    filename = ""

    # Add params to the list below if you wish for them to appear in the filename
    desired_order_list = ["model", "eps", "k", "split"]
    reordered_params = reorder_params(params, desired_order_list)

    for k,v in reordered_params.items():
        filename += k + str(v) + "_"
    if format == "joblib":
        local_path = f"models/{filename}.joblib"
        with open(f'../{local_path}', 'wb') as f:
            joblib.dump(model, f)
        upload_model_to_bucket(local_path)
    elif format == "keras":
        local_path = f"models/{filename}.keras"
        model.save(f'../{local_path}')
        upload_model_to_bucket(local_path)
    else:
        try:
            raise ValueError("Format can only either be 'joblib' or 'keras'")
        except ValueError as err:
            print(err)
