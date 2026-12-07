"""
This module encodes the dataframe sequences using the kmer-encoding method.
"""

import numpy as np
from virus_radar_ai.preprocessing.ohe_encode import one_hot_encode

def kmer_encode(sequence, k):

    sequence_split = []
    for i in range(len(sequence) - k + 1):
        sequence_split.append(sequence[i:i+k])

    encoded_kmers = []
    for kmer in sequence_split:
        encoded_kmers.append(one_hot_encode(kmer))

    return np.array(encoded_kmers)


def add_kmer_column(dataframe, k):
    """
    Returns a dataframe with an additional column containing the one-hot encoded kmers.
    """

    dataframe['kmer_sequence'] = dataframe['sequence'].apply(kmer_encode, k=k)
    return dataframe
