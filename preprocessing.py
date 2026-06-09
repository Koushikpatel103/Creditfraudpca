"""
preprocessing.py
Loads, validates, and scales transaction data.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

REQUIRED_COLS = ['Time', 'Amount']  # V1-V28 are optional but expected
V_COLS = [f'V{i}' for i in range(1, 29)]


def load_data(path_or_buffer):
    """Load a CSV (filepath or BytesIO). Returns raw DataFrame."""
    df = pd.read_csv(path_or_buffer)
    df.columns = df.columns.str.strip()
    return df


def validate(df):
    """
    Returns (is_valid: bool, message: str, feature_cols: list).
    Accepts datasets with or without a 'Class' column.
    Accepts any V* columns present (at least 2 required).
    """
    present_v = [c for c in V_COLS if c in df.columns]
    missing_required = [c for c in REQUIRED_COLS if c not in df.columns]

    if missing_required:
        return False, f"Missing required columns: {missing_required}", []
    if len(present_v) < 2:
        return False, "Need at least V1 and V2 columns for PCA visualisation.", []

    feature_cols = present_v + ['Amount']
    return True, "OK", feature_cols


def preprocess(df, feature_cols):
    """
    Scale features. Returns:
        X_raw   – unscaled feature matrix (numpy)
        X_scaled – StandardScaler-scaled matrix
        scaler   – fitted scaler
        amounts  – raw Amount series
        times    – raw Time series (seconds)
        true_labels – Class column if present, else None
    """
    X_raw = df[feature_cols].fillna(0).values
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_raw)

    amounts = df['Amount'].values
    times   = df['Time'].values if 'Time' in df.columns else np.arange(len(df))
    true_labels = df['Class'].values if 'Class' in df.columns else None

    return X_raw, X_scaled, scaler, amounts, times, true_labels
