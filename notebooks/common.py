"""Shared constants and helpers for the processing, model and forecast notebooks."""
import numpy as np
import pandas as pd

TARGET = 'AvgHousePrice'
EXOGENOUS = ['MedianHouseholdIncome', 'Population', 'CPI', 'Unemployment']
LAGS = [1, 2, 3, 6, 12]
MA_WINDOWS = [3, 6, 12]
SEQ_LENGTH = 12
SEED = 42

FEATURES_PATH = '../data/processed/features.csv'
MODEL_PATH = '../models/house_price_lstm_model.keras'
FEATURE_SCALER_PATH = '../models/feature_scaler.joblib'
TARGET_SCALER_PATH = '../models/target_scaler.joblib'


def add_features(df):
    """Add price lags, moving averages, YoY changes and month dummies.

    `df` needs a monthly DatetimeIndex plus the TARGET and EXOGENOUS columns.
    The same function is used in processing and when extending the series in
    the forecast, so the features are always computed the same way.
    """
    df = df[[TARGET] + EXOGENOUS].copy()
    price = df[TARGET]
    for lag in LAGS:
        df[f'Price_Lag_{lag}'] = price.shift(lag)
    for w in MA_WINDOWS:
        df[f'Price_{w}M_MA'] = price.rolling(window=w).mean()
    df['YoY_Price_Change'] = price.pct_change(12)
    df['YoY_Population_Change'] = df['Population'].pct_change(12)
    df['YoY_Income_Change'] = df['MedianHouseholdIncome'].pct_change(12)
    for m in range(2, 13):
        df[f'Month_{m}'] = (df.index.month == m).astype(int)
    return df


def input_columns(df):
    """Model inputs: every feature column except the target itself."""
    return [c for c in df.columns if c != TARGET]


def create_sequences(X, y, seq_length=SEQ_LENGTH):
    """Windows of `seq_length` rows of X, each paired with y of the next row.

    Returns X windows, y targets and the positional index of each target row.
    """
    Xs, ys, idx = [], [], []
    for i in range(len(X) - seq_length):
        Xs.append(X[i:i + seq_length])
        ys.append(y[i + seq_length])
        idx.append(i + seq_length)
    return np.array(Xs), np.array(ys), np.array(idx)
