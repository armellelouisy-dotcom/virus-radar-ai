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
from sklearn.model_selection import GroupShuffleSplit, train_test_split

def similarity(k: 8, eps: 0.05):
    df_final, df_test = test_split()
    tfidf_vector = TfidfVectorizer(analyzer="char", ngram_range=(k, k), lowercase=False, dtype= np.float32)
    X_tfidf = tfidf_vector.fit_transform(df_final['sequence'])

    nn = NearestNeighbors(radius=eps, metric="cosine", algorithm="brute", n_jobs=-1)
    nn.fit(X_tfidf)
    matrix = nn.radius_neighbors_graph(X_tfidf, mode="distance")

    return matrix, df_final

def clusterizer():
    matrix, df_final = similarity()
    labels = DBSCAN(eps=0.05, min_samples=2, metric="precomputed").fit_predict(matrix)
    df_final.loc[df_final['sequence'].index, 'cluster'] = labels
    return df_final

def export_clusters():
    dataframe = clusterizer()
    return dataframe.to_csv('../data/raw_data/df_final_clusters_cosine.csv')

def my_train_test_split():

    """""
    splits the clusters intro 3 groups
    """""

    #import clustered dataframe
    df_final = clusterizer()

    #counts number of sequences in each cluster
    cluster_sizes = df_final["cluster"].value_counts()

    #selects all sequences identified as noise by dbscan
    df_noise = df_final[df_final["cluster"] == -1]

    #selects clusters containing less than 50sequences
    #creates a df contraining only those sequences
    cluster_head = cluster_sizes[(cluster_sizes > -1) & (cluster_sizes < 50)].index
    df_head = df_final[df_final["cluster"].isin(cluster_head)]

    #selects clusters containing between 50 and 100 sequences
    #create df contraining only those sequences
    cluster_tail = cluster_sizes[(cluster_sizes >= 50) & (cluster_sizes <= 100)].index
    df_tail = df_final[df_final["cluster"].isin(cluster_tail)]


    """""
    splits each groups into train-val
    """""

    #splits the noise into train and test subsets
    train_noise, val_noise = train_test_split(df_noise, test_size=0.2, random_state=42)

    #splits into train and val subsets while keeping clusters together:
    #by generating indices for train and val subsets
    split = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, val_idx = next(split.split(df_head, groups=df_head["cluster"]))
    train_idx, val_idx = next(split.split(df_tail, groups=df_tail["cluster"]))


    #selects train & val sequences using indices
    train = df_final.iloc[train_idx]
    val = df_final.iloc[val_idx]


    # combine each subsets into large train and val df
    train = pd.concat([train, train_noise]).reset_index(drop=True)
    val = pd.concat([val, val_noise]).reset_index(drop=True)

    return train, val
