"""Shared data loading, features and helpers for the processing, model and forecast notebooks."""
import numpy as np
import pandas as pd

TARGET = 'AvgHousePrice'
EXOGENOUS = ['MedianHouseholdIncome', 'Population', 'CPI', 'Unemployment', 'MortgageRate']
SEQ_LENGTH = 12
SEED = 42

RAW_DIR = '../data/raw/'
MONTHLY_PATH = '../data/processed/monthly.csv'
MODEL_DIR = '../models/'

# FRED series: file name (= FRED id) -> column name used here
FRED_SERIES = {
    'MEHOINUSA672N': 'MedianHouseholdIncome',  # annual, real median household income
    'POPTHM': 'Population',                    # monthly, thousands
    'CPIAUCSL': 'CPI',                         # monthly, seasonally adjusted
    'UNRATE': 'Unemployment',                  # monthly, %
    'MORTGAGE30US': 'MortgageRate',            # weekly, 30-year fixed, %
}


def load_house_prices(path=RAW_DIR + 'HOUSEPRICES.csv'):
    """Monthly average Zillow home value over a fixed set of cities.

    Only cities with data for every month are used: the number of cities in
    the file grows over time, and averaging whatever is present each month
    would mix real price changes with changes in which cities are counted.
    """
    df = pd.read_csv(path)
    date_cols = [c for c in df.columns if c[:2] in ('19', '20')]
    complete = df[df[date_cols].notna().all(axis=1)]
    s = complete[date_cols].mean()
    s.index = pd.to_datetime(s.index)
    return s.rename(TARGET), len(complete), len(df)


def load_fred(series_id):
    df = pd.read_csv(RAW_DIR + f'{series_id}.csv', index_col=0, parse_dates=True)
    s = pd.to_numeric(df.iloc[:, 0], errors='coerce').dropna()
    # Weekly series -> monthly mean; monthly/annual -> carried forward to month end
    if len(s) > 1 and (s.index[1] - s.index[0]).days < 28:
        return s.resample('ME').mean()
    return s.resample('ME').last().ffill()


def load_monthly_data():
    """Price + macro series on a common month-end index (raw values, no features)."""
    price, n_complete, n_total = load_house_prices()
    cols = [price] + [load_fred(sid).rename(name) for sid, name in FRED_SERIES.items()]
    df = pd.concat(cols, axis=1)
    df = df.loc[price.index.min():price.index.max()]
    # Annual income is published with a lag: carry the last value forward
    df = df.ffill()
    return df[[TARGET] + EXOGENOUS].dropna(), n_complete, n_total


# ---------------------------------------------------------------------------
# Feature sets. Each takes the raw monthly frame (TARGET + EXOGENOUS) and returns
# the model inputs. They are also used when extending the series in the forecast,
# so features are always computed the same way.
# ---------------------------------------------------------------------------

def _month_dummies(index):
    return pd.DataFrame({f'Month_{m}': (index.month == m).astype(int) for m in range(2, 13)}, index=index)


def features_levels(df, mortgage=True):
    """Original thesis features: price lags/MAs in dollars, macro series as levels."""
    p = df[TARGET]
    out = pd.DataFrame(index=df.index)
    for c in ['MedianHouseholdIncome', 'Population', 'CPI', 'Unemployment'] + (['MortgageRate'] if mortgage else []):
        out[c] = df[c]
    for lag in [1, 2, 3, 6, 12]:
        out[f'Price_Lag_{lag}'] = p.shift(lag)
    for w in [3, 6, 12]:
        out[f'Price_{w}M_MA'] = p.rolling(w).mean()
    out['YoY_Price_Change'] = p.pct_change(12)
    out['YoY_Population_Change'] = df['Population'].pct_change(12)
    out['YoY_Income_Change'] = df['MedianHouseholdIncome'].pct_change(12)
    return pd.concat([out, _month_dummies(df.index)], axis=1)


def features_changes(df):
    """Everything as rates of change, so values stay in a similar range over time."""
    p = df[TARGET]
    r = p.pct_change()
    out = pd.DataFrame(index=df.index)
    for lag in range(0, 6):
        out[f'Ret_Lag_{lag}'] = r.shift(lag)   # Ret_Lag_0 = this month's change
    out['Ret_6M'] = p.pct_change(6)
    out['Ret_12M'] = p.pct_change(12)
    out['Income_YoY'] = df['MedianHouseholdIncome'].pct_change(12)
    out['Population_YoY'] = df['Population'].pct_change(12)
    out['CPI_YoY'] = df['CPI'].pct_change(12)
    out['Unemployment'] = df['Unemployment']
    out['Unemployment_Chg_12M'] = df['Unemployment'].diff(12)
    out['MortgageRate'] = df['MortgageRate']
    out['MortgageRate_Chg_12M'] = df['MortgageRate'].diff(12)
    return pd.concat([out, _month_dummies(df.index)], axis=1)


def features_returns(df, mortgage=False):
    """Only the monthly price change (the LSTM sees the last SEQ_LENGTH of them), optionally mortgage rates."""
    out = pd.DataFrame({'Ret': df[TARGET].pct_change()}, index=df.index)
    if mortgage:
        out['MortgageRate'] = df['MortgageRate']
        out['MortgageRate_Chg_12M'] = df['MortgageRate'].diff(12)
    return out


FEATURE_SETS = {
    'levels (thesis)': lambda df: features_levels(df, mortgage=False),
    'levels + mortgage': features_levels,
    'changes + mortgage': features_changes,
    'returns only': features_returns,
    'returns + mortgage': lambda df: features_returns(df, mortgage=True),
}


def monthly_returns(df):
    """returns[k] = % change of the price from month k-1 to month k."""
    return df[TARGET].pct_change()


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


def extend_one_month(base, price):
    """Append a month with the given price, holding the macro series at their last values."""
    row = base.iloc[[-1]].copy()
    row.index = [base.index[-1] + pd.offsets.MonthEnd(1)]
    row[TARGET] = price
    return pd.concat([base, row])
