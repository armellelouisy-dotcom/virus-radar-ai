"""
This module encodes the sequences in the dataset using a tokenization method
with each nucleotide represented by a number between 1 and 4.
"""

def tokens_encode(sequence):
    mapping = {
        'A': 1,
        'C': 2,
        'G': 3,
        'T': 4
    }

    return [
        mapping.get(base, [0])
        for base in sequence
    ]

def add_tokens_column(dataframe):
    """
    Returns a dataframe with an additional column with the tokenized sequence.
    """

    dataframe['tok_sequence'] = dataframe['sequence'].apply(tokens_encode)

    return dataframe
