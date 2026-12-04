"""
This module loads the data and merges it into one dataset.
"""

import os
import pandas as pd
from pathlib import Path
from datasets import load_dataset
from virus_radar_ai.preprocessing.token_encode import tokens_encode

PROJECT_ROOT = Path.cwd().parent
DATA_DIR = PROJECT_ROOT / "data" / "data_splits"

def load_HF_datasplits():
    """
    Fetches the datasets from Hugging Face and returns the training, validation and test
    dataframes which it conveniently stores in the data/data_splits folder if it hasn't
    done so before
    """
    if (DATA_DIR / "train_hf.csv").exists() \
        & (DATA_DIR / "val_hf.csv").exists() \
        & (DATA_DIR / "test_hf.csv").exists():

        df_train = pd.read_csv(DATA_DIR / "train_hf.csv")
        df_val = pd.read_csv(DATA_DIR / "val_hf.csv")
        df_test = pd.read_csv(DATA_DIR / "test_hf.csv")

    else:

        ds = load_dataset("duttaprat/HVUE",
            data_dir="Pathogenicity/standard_capped_1000bp",
            data_files={"train": "train.csv", "validation": "dev.csv", "test": "test.csv"})

        df_train = pd.DataFrame(ds['train'])
        df_val = pd.DataFrame(ds['validation'])
        df_test = pd.DataFrame(ds['test'])

        DATA_DIR.mkdir(parents=True, exist_ok=True)
        df_train.to_csv(DATA_DIR / "train_hf.csv", index=False)
        df_val.to_csv(DATA_DIR / "val_hf.csv", index=False)
        df_test.to_csv(DATA_DIR / "test_hf.csv", index=False)

    return df_train, df_val, df_test

def data_merge():
    """
    Merges the three datasets that were loaded from Hugging Face to create one
    complete dataset and drops possible duplicates.
    """
    df_train, df_val, df_test = load_HF_datasplits()
    df_all = pd.concat([df_train, df_val, df_test])
    df_final = df_all.drop_duplicates()

    return df_final

def data_cleaner():
    """
    Cleans the merged dataset, removing the rows that have other values than the
    A, T, C, G nucleotides, shuffles and reindexes.
    """
    dataset = data_merge()
    df_clean = dataset[dataset['sequence'].apply(tokens_encode).map(lambda x : [0] not in x)]
    df_clean = df_clean.sample(frac=1).reset_index(drop=True)
    return df_clean
