import pandas as pd
import numpy as np
import os
import joblib
from sklearn.model_selection import train_test_split
from optbinning import BinningProcess

def load_and_split_data(data_path="Data/cs-training.csv", test_size=0.2, random_state=42):
    """
    Loads raw credit dataset and splits cleanly into train/test to prevent data leakage.
    """
    print(f"Loading data from {data_path}...")
    df = pd.read_csv(data_path, index_col=0)
    target_col = "SeriousDlqin2yrs"
    
    X = df.drop(columns=[target_col])
    y = df[target_col]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    print(f"Train samples: {len(X_train)} (Default rate: {y_train.mean():.2%})")
    print(f"Test samples: {len(X_test)} (Default rate: {y_test.mean():.2%})")
    return X_train, X_test, y_train, y_test

def build_woe_binning_process(variable_names, max_n_bins=6, min_prebin_size=0.05):
    """
    Builds monotonic Optimal Binning Process for WoE transformation.
    """
    binning_process = BinningProcess(
        variable_names=variable_names,
        max_n_bins=max_n_bins,
        min_prebin_size=min_prebin_size,
        special_codes=None
    )
    return binning_process

def compute_iv_summary(binning_process):
    """
    Extracts Information Value (IV) summary from fitted BinningProcess.
    """
    summary_df = binning_process.summary()
    def categorize_iv(iv):
        if iv < 0.02: return "Useless / Suspicious (< 0.02)"
        elif iv < 0.1: return "Weak (0.02 - 0.1)"
        elif iv < 0.3: return "Medium (0.1 - 0.3)"
        elif iv < 0.5: return "Strong (0.3 - 0.5)"
        else: return "Very Strong / Suspicious (> 0.5)"
        
    summary_df["Predictive_Power"] = summary_df["iv"].apply(categorize_iv)
    return summary_df.sort_values(by="iv", ascending=False)
