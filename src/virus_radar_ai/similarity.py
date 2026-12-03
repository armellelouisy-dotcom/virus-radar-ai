"""
This module creates similarity matrices between sequences using the Cosine and
Jaccard methods.
"""

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

def cosine_sim(k: int, dataframe):
    """
    This function creates the similarity matrix using the Cosine method, with
    k as a parameter representing the k-mers we choose.
    """
    vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(k, k), lowercase=False)
    X_kmer = pd.DataFrame(vectorizer.fit_transform(dataframe['sequence']).toarray(),
                          columns = vectorizer.get_feature_names_out())
