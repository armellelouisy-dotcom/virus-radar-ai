"""
TRAIN-TEST-SPLIT third step:
splits the sequences into train, test, validation according to their clustering.
"""

from sklearn.model_selection import GroupShuffleSplit, train_test_split
import pandas as pd


def my_train_test_split(df_train, dbscan):

    """""
    splits the clusters intro 3 groups
    """""

    borne = df_train.describe().loc["75%", "cluster"]

    #adds DBSCAN cluster labels to the df
    df_train["cluster"] = dbscan

    #counts number of sequences in each cluster
    cluster_sizes = df_train["cluster"].value_counts()

    #selects all sequences identified as noise by dbscan
    df_noise = df_train[df_train["cluster"] == -1]

    #selects clusters containing less than 50sequences
    #creates a df contraining only those sequences
    cluster_head = cluster_sizes[(cluster_sizes.index > -1) & (cluster_sizes.index < borne)].index
    df_head = df_train[df_train["cluster"].isin(cluster_head)]

    #selects clusters containing between 50 and 100 sequences
    #create df contraining only those sequences
    cluster_tail = cluster_sizes[(cluster_sizes.index >= borne)].index
    df_tail = df_train[df_train["cluster"].isin(cluster_tail)]


    """""
    splits each groups into train-val
    """""

    #splits the noise into train and test subsets
    train_noise, val_noise = train_test_split(df_noise, test_size=0.2, random_state=42)

    #splits into train and val subsets while keeping clusters together:
    #by generating indices for train and val subsets
    split = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)

    train_idx_head, val_idx_head = next(split.split(df_head, groups=df_head["cluster"]))
    train_idx_tail, val_idx_tail = next(split.split(df_tail, groups=df_tail["cluster"]))

    train_idx = np.concatenate([train_idx_head, train_idx_tail])
    val_idx = np.concatenate([val_idx_head, val_idx_tail])

    #selects train & val sequences using indices
    train = df_train.iloc[train_idx]
    val = df_train.iloc[val_idx]


    # combine each subsets into large train and val df
    train = pd.concat([train, train_noise]).reset_index(drop=True)
    val = pd.concat([val, val_noise]).reset_index(drop=True)

    return train, val
