"""
This module encodes the dataframe sequences using the one-hot-encoding method.
"""

import numpy as np

def one_hot_encode(sequence):

    mapping = {
        'A': [1, 0, 0, 0],
        'C': [0, 1, 0, 0],
        'G': [0, 0, 1, 0],
        'T': [0, 0, 0, 1]
    }

    return np.array([
        mapping.get(base, [0, 0, 0, 0])
        for base in sequence
    ], dtype=np.float32)

def add_ohe_column(dataframe):
    """
    Returns a dataframe with an additional column with the encoded sequence
    """

    dataframe['ohe_sequence'] = dataframe['sequence'].apply(one_hot_encode)

    return dataframe
