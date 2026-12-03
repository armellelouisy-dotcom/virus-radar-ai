"""
This module splits the clean dataframe randomly into a train/val dataframe and
a test dataframe.
"""

from virus_radar_ai.load_data import data_cleaner

def test_split():
    df_clean = data_cleaner()
    df_test = df_clean.sample(round(0.05*len(df_clean)))
    df_final = df_clean.drop(df_test.index).reset_index(drop=True)
    return df_final, df_test
