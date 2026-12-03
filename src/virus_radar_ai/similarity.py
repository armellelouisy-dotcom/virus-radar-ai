"""
This module creates similarity matrices between sequences using the Cosine and
Jaccard methods.
"""

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from pyminhash import MinHash
from scipy.sparse import coo_matrix, diags
from sklearn.metrics.pairwise import cosine_similarity

def cosine_sim(k: int, h: int, dataframe):
    """
    This function creates the similarity matrix using the Cosine method, with
    k as a parameter representing the k-mers we choose.
    """
    vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(k, k), lowercase=False)
    X_sim = pd.DataFrame(vectorizer.fit_transform(dataframe['sequence'].head(h)).toarray(),
                          columns = vectorizer.get_feature_names_out())

    # 2. Matrice de similarité cosinus entre séquences
    sim_matrix = pd.DataFrame(cosine_similarity(X_sim))
    return sim_matrix



def jaccard_sim(k: int, h: int, nhash: int, dataframe):
    """
    This function creates the similarity matrix using the jaccard method using PyMinHash, with
    k as a parameter representing the k-mers we choose.
    """
    myHasher = MinHash(n_hash_tables=nhash, ngram_range=(k,k), analyzer= 'char')
    J_sim = pd.DataFrame(myHasher.fit_predict(dataframe.head(h), 'sequence'))

    data= np.array(J_sim["jaccard_sim"])
    x= np.array(J_sim["row_number_1"])
    y=np.array(J_sim["row_number_2"])

    demi_matrice = coo_matrix((data, (x, y)), shape= (h,h))
    matrice_jac = (demi_matrice + demi_matrice.T - diags(demi_matrice.diagonal())).tocoo()
    return matrice_jac



