"""
This module encodes the dataframe sequences using the kmer-encoding method.
"""

import numpy as np



def kmer_encode(sequence, k):
        sequence_split = []
        for i in range(0, len(sequence) - k + 1):
            sequence_split.append(sequence[i : i + k])
        return sequence_split


def add_kmer_column(dataframe, k):
    """
    Returns a dataframe with an additional column with the kmer sequence
    """

    dataframe['kmer_sequence'] = dataframe['sequence'].apply(kmer_encode,k=k)

    return dataframe
