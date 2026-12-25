"""Walk-forward comparison of all models and feature sets.

Run from the notebooks/ folder:
    python walk_forward.py                 # everything (~20 min, mostly LSTM training)
    python walk_forward.py "LSTM | returns" # only configs whose name contains the given text
Results are written to ../results/walk_forward_<filter>.csv
"""
import os
import sys
import time
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
import pandas as pd

from common import TARGET, FEATURE_SETS, load_monthly_data
from forecasting import NaiveModel, MomentumModel, ARModel, RidgeModel, LSTMEnsemble, walk_forward, summarize

ORIGINS = [pd.Timestamp(f'{y}-12-31') for y in range(2010, 2025, 2)]   # retrain every 2 years

CONFIGS = {'Naive': NaiveModel, 'Momentum': MomentumModel, 'AR(3) on returns': ARModel}
for fs in FEATURE_SETS:
    CONFIGS[f'Ridge | {fs}'] = lambda fs=fs: RidgeModel(fs)
    CONFIGS[f'LSTM | {fs}'] = lambda fs=fs: LSTMEnsemble(fs, n_seeds=3)

if __name__ == '__main__':
    only = sys.argv[1:]
    base, _, _ = load_monthly_data()
    price = base[TARGET]
    rows, t0 = {}, time.time()
    for name, make in CONFIGS.items():
        if only and name not in ('Naive', 'Momentum') and not any(o in name for o in only):
            continue
        one_step, errors = walk_forward(make, base, ORIGINS)
        rows[name] = summarize(one_step, errors, price)
        print(f'{name:<30} done ({time.time() - t0:.0f}s)', flush=True)
    res = pd.DataFrame(rows).T
    print(f'\nTest months {one_step.index[0]:%Y-%m}..{one_step.index[-1]:%Y-%m}, '
          f'{len(errors)} recursive forecast starts')
    print(res.round(3).to_string())
    os.makedirs('../results', exist_ok=True)
    tag = '_'.join(only).replace(' ', '').replace('|', '-') or 'all'
    res.round(4).to_csv(f'../results/walk_forward_{tag}.csv')
