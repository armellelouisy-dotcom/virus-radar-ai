"""
This module splits the final dataframe into a train and a val dataframe after
removing the test dataframe randomly. It uses the Cosine method to find
similarity between sequences and then clusterizes them and splits them into
each dataframe.
"""

from virus_radar_ai.preprocessing.test_splitter import test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors
from sklearn.cluster import DBSCAN
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from pathlib import Path

PROJECT_ROOT = Path.cwd().parent
DATA_DIR = PROJECT_ROOT / "data" / "raw_data"

def similarity(k, eps):
    df_final, df_test = test_split()
    tfidf_vector = TfidfVectorizer(analyzer="char", ngram_range=(k, k), lowercase=False, dtype= np.float32)
    X_tfidf = tfidf_vector.fit_transform(df_final['sequence'])

    nn = NearestNeighbors(radius=eps, metric="cosine", algorithm="brute", n_jobs=-1)
    nn.fit(X_tfidf)
    matrix = nn.radius_neighbors_graph(X_tfidf, mode="distance")

    return matrix, df_final, df_test

def clusterizer(k, eps):
    matrix, df_final, df_test = similarity(k, eps)
    labels = DBSCAN(eps=eps, min_samples=2, metric="precomputed").fit_predict(matrix)
    df_final.loc[df_final['sequence'].index, 'cluster'] = labels

    # Exports clean dataframe with clusters and test dataframe.
    df_final.to_csv(f'../data/raw_data/df_clusters/df_clusters_{eps}_k{k}.csv',
                    index=False)

    df_test.to_csv(f'../data/raw_data/df_test/df_test_{eps}_k{k}.csv',
                   index=False)

    return df_final, df_test

def my_train_test_split(k: 8, eps: 0.05):

    """""
    Splits the clusters into 3 groups
    """""

    if (DATA_DIR / f"df_train/df_train_{eps}_k{k}.csv").exists() \
        & (DATA_DIR / f"df_val/df_val_{eps}_k{k}.csv").exists() \
        & (DATA_DIR / f"df_test/df_test_{eps}_k{k}.csv").exists():

        df_train = pd.read_csv(DATA_DIR / f"df_train/df_train_{eps}_k{k}.csv")
        df_val = pd.read_csv(DATA_DIR / f"df_val/df_val_{eps}_k{k}.csv")
        df_test = pd.read_csv(DATA_DIR / f"df_test/df_test_{eps}_k{k}.csv")

    else:

        if (DATA_DIR / f"df_clusters/df_clusters_{eps}_k{k}.csv").exists() \
            & (DATA_DIR / f"df_test/df_test_{eps}_k{k}.csv").exists():
            df_final = pd.read_csv(DATA_DIR / f"df_clusters/df_clusters_{eps}_k{k}.csv")
            df_test = pd.read_csv(DATA_DIR / f"df_test/df_test_{eps}_k{k}.csv")

        else:
            #import clustered dataframe
            df_final, df_test = clusterizer(k, eps)

        borne = df_final.describe().loc["75%", "cluster"]

        #counts number of sequences in each cluster
        cluster_sizes = df_final["cluster"].value_counts()

        #selects all sequences identified as noise by dbscan
        df_noise = df_final[df_final["cluster"] == -1]

        #selects clusters containing less than 50sequences
        #creates a df contraining only those sequences
        cluster_head = cluster_sizes[(cluster_sizes.index > -1) & (cluster_sizes.index < borne)].index
        df_head = df_final[df_final["cluster"].isin(cluster_head)]

        #selects clusters containing between 50 and 100 sequences
        #create df contraining only those sequences
        cluster_tail = cluster_sizes[(cluster_sizes.index >= borne)].index
        df_tail = df_final[df_final["cluster"].isin(cluster_tail)]


        """""
        Splits each groups into train-val
        """""

        train_noise, val_noise = train_test_split(df_noise, test_size=0.2, random_state=42)

        #splits into train and val subsets while keeping clusters together:
        #by generating indices for train and val subsets
        split = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)

        train_idx_head, val_idx_head = next(split.split(df_head, groups=df_head["cluster"]))
        train_idx_tail, val_idx_tail = next(split.split(df_tail, groups=df_tail["cluster"]))

        train_idx = np.concatenate([train_idx_head, train_idx_tail])
        val_idx = np.concatenate([val_idx_head, val_idx_tail])


        #selects train & val sequences using indices
        df_train = df_final.iloc[train_idx]
        df_val = df_final.iloc[val_idx]


        # combine each subsets into large train and val df
        df_train = pd.concat([df_train, train_noise]).reset_index(drop=True)
        df_val = pd.concat([df_val, val_noise]).reset_index(drop=True)

        # Exports train and val dataframes
        df_train.to_csv(f'../data/raw_data/df_train/df_train_{eps}_k{k}.csv',
                        index=False)
        df_val.to_csv(f'../data/raw_data/df_val/df_val_{eps}_k{k}.csv',
                        index=False)
        params = {
            "eps": eps,
            "k": k,
            "split": "custom"
        }
    return df_train, df_val, df_test, params
