"""
This module saves a trained model.
"""

import joblib

def reorder_params(params, desired_order):
    """
    Returns the ordered list of parameters so that they can be string interpolated
    in the exact same sequence no matter the order in which the params were given
    """
    return {k: params[k] for k in desired_order if k in params}

def save_joblib(model, params, format):
    """
    Saves the model with a filename in the following order
    params = {
        "model": str,
        "eps": float,
        "k" : int,
        "split": "hf" | "custom",
    }
    """
    filename = ""

    # Add params to the list below if you wish for them to appear in the filename
    desired_order_list = ["model", "eps", "k", "split"]
    reordered_params = reorder_params(params, desired_order_list)

    for k,v in reordered_params.items():
        filename += k + str(v) + "_"
    if format == "joblib":
        with open(f'../models/{filename}.joblib', 'wb') as f:
            joblib.dump(model, f)
    elif format == "keras":
        model.save(f'../models/{filename}.keras')
    else:
        try:
            raise ValueError("Format can only either be 'joblib' or 'keras'")
        except ValueError as err:
            print(err)
