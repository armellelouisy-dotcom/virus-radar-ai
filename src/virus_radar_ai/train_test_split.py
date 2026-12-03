"""
This module splits the final dataframe into a train and a val dataframe after
removing the test dataframe randomly. It uses the Cosine method to find
similarity between sequences and then clusterizes them and splits them into
each dataframe.
"""

from virus_radar_ai.test_splitter import test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors
from sklearn.cluster import DBSCAN
import numpy as np
import pandas as pd

def similarity(k: 8, eps: 0.05):
    df_final, df_test = test_split()
    tfidf_vector = TfidfVectorizer(analyzer="char", ngram_range=(k, k), lowercase=False, dtype= np.float32)
    X_tfidf = tfidf_vector.fit_transform(df_final['sequence'])

    nn = NearestNeighbors(radius=eps, metric="cosine", algorithm="brute", n_jobs=-1)
    nn.fit(X_tfidf)
    matrix = nn.radius_neighbors_graph(X_tfidf, mode="distance")

    return matrix

def clusterizer(dataframe):
    matrix = similarity()
    labels = DBSCAN(eps=eps, min_samples=2, metric="precomputed").fit_predict(matrix)
    dataframe.loc[dataframe['sequence'].index, 'cluster'] = labels
    return dataframe

def export_clusters():
    dataframe = clusterizer()
    return dataframe.to_csv('../data/raw_data/df_final_clusters_cosine.csv')
