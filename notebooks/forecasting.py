"""Models, recursive forecasting and walk-forward evaluation.

Every model predicts next month's % change of the average house price and
exposes the same interface:
    fit(base)                     -> self, trained on the raw monthly frame `base`
    predict_next(base)            -> array (n_members,) of predicted changes for the month after base
    predict_one_step(base, months)-> array (len(months), n_members), each from the true data before that month
"""
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LinearRegression, RidgeCV

from common import TARGET, SEQ_LENGTH, SEED, FEATURE_SETS, monthly_returns, create_sequences, extend_one_month


class NaiveModel:
    """Next month's price = this month's (0% change)."""
    def fit(self, base):
        return self

    def predict_next(self, base):
        return np.zeros(1)

    def predict_one_step(self, base, months):
        return np.zeros((len(months), 1))


class MomentumModel:
    """This month's % change repeats."""
    def fit(self, base):
        return self

    def predict_next(self, base):
        return np.array([monthly_returns(base).iloc[-1]])

    def predict_one_step(self, base, months):
        r = monthly_returns(base)
        return r.shift(1).loc[months].to_numpy()[:, None]


class ARModel:
    """Linear regression of next month's change on the last `p` monthly changes."""
    def __init__(self, p=3):
        self.p = p

    def _lags(self, base):
        r = monthly_returns(base)
        return np.column_stack([r.shift(k) for k in range(self.p)]), r

    def fit(self, base):
        X, r = self._lags(base)
        y = r.shift(-1).to_numpy()
        ok = ~np.isnan(X).any(axis=1) & ~np.isnan(y)
        self.m = LinearRegression().fit(X[ok], y[ok])
        return self

    def predict_next(self, base):
        X, _ = self._lags(base)
        return self.m.predict(X[-1:])

    def predict_one_step(self, base, months):
        X, _ = self._lags(base)
        pos = [base.index.get_loc(m) - 1 for m in months]
        return self.m.predict(X[pos])[:, None]


def _features(feature_set, base):
    return FEATURE_SETS[feature_set](base)


def _training_frame(feature_set, base):
    F = _features(feature_set, base)
    F = F.loc[F.notna().all(axis=1).idxmax():]   # drop warm-up rows (lags, YoY need history)
    return F, monthly_returns(base).loc[F.index]


class RidgeModel:
    """Ridge regression on the current month's features."""
    def __init__(self, feature_set):
        self.feature_set = feature_set

    def fit(self, base):
        F, r = _training_frame(self.feature_set, base)
        self.fx = MinMaxScaler().fit(F)
        self.m = RidgeCV(alphas=np.logspace(-4, 3, 15)).fit(self.fx.transform(F)[:-1], r.to_numpy()[1:])
        return self

    def predict_next(self, base):
        return self.m.predict(self.fx.transform(_features(self.feature_set, base).iloc[[-1]]))

    def predict_one_step(self, base, months):
        Fs = self.fx.transform(_features(self.feature_set, base))
        pos = [base.index.get_loc(m) - 1 for m in months]
        return self.m.predict(Fs[pos])[:, None]


class LSTMEnsemble:
    """Several small LSTMs trained with different seeds; each sees the last
    `seq_length` months of features and predicts next month's % change."""

    def __init__(self, feature_set='returns only', n_seeds=5, units=(32, 16), seq_length=SEQ_LENGTH):
        self.feature_set, self.n_seeds, self.units, self.seq_length = feature_set, n_seeds, units, seq_length

    def _build(self, input_shape):
        from tensorflow.keras import Sequential
        from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
        m = Sequential([Input(shape=input_shape),
                        LSTM(self.units[0], return_sequences=True), Dropout(0.2),
                        LSTM(self.units[1]), Dropout(0.2),
                        Dense(1)])
        m.compile(optimizer='adam', loss='mse')
        return m

    def fit(self, base, val_fraction=0.15):
        import tensorflow as tf
        from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
        F, r = _training_frame(self.feature_set, base)
        # Scalers are fit on this training data only
        self.fx = MinMaxScaler().fit(F)
        self.fy = MinMaxScaler().fit(r.to_numpy()[1:, None])
        X, y, _ = create_sequences(self.fx.transform(F), self.fy.transform(r.to_numpy()[:, None]).ravel(), self.seq_length)
        n_val = max(int(len(X) * val_fraction), 12)   # last windows (most recent months) for early stopping
        self.models, self.histories = [], []
        for s in range(self.n_seeds):
            tf.keras.utils.set_random_seed(SEED + s)
            m = self._build(X.shape[1:])
            h = m.fit(X[:-n_val], y[:-n_val], validation_data=(X[-n_val:], y[-n_val:]),
                      epochs=300, batch_size=16, verbose=0,
                      callbacks=[EarlyStopping(monitor='val_loss', patience=20, restore_best_weights=True),
                                 ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=7, min_lr=1e-4)])
            self.models.append(m)
            self.histories.append(h.history)
        return self

    def _predict_windows(self, W):
        W = W.astype('float32')
        return np.column_stack([self.fy.inverse_transform(m(W, training=False).numpy()).ravel() for m in self.models])

    def predict_next(self, base):
        Xs = self.fx.transform(_features(self.feature_set, base).iloc[-self.seq_length:])
        return self._predict_windows(Xs[np.newaxis])[0]

    def predict_one_step(self, base, months):
        # Features only look backwards, so computing them on the full series is safe
        Fs = self.fx.transform(_features(self.feature_set, base))
        L = self.seq_length
        W = np.stack([Fs[q - L:q] for q in (base.index.get_loc(m) for m in months)])
        return self._predict_windows(W)

    def save(self, directory):
        os.makedirs(directory, exist_ok=True)
        for i, m in enumerate(self.models):
            m.save(os.path.join(directory, f'lstm_{i}.keras'))
        joblib.dump({'feature_set': self.feature_set, 'n_seeds': self.n_seeds, 'units': self.units,
                     'seq_length': self.seq_length, 'fx': self.fx, 'fy': self.fy},
                    os.path.join(directory, 'lstm_ensemble.joblib'))

    @classmethod
    def load(cls, directory):
        from tensorflow.keras.models import load_model
        meta = joblib.load(os.path.join(directory, 'lstm_ensemble.joblib'))
        obj = cls(meta['feature_set'], meta['n_seeds'], meta['units'], meta['seq_length'])
        obj.fx, obj.fy = meta['fx'], meta['fy']
        obj.models = [load_model(os.path.join(directory, f'lstm_{i}.keras')) for i in range(meta['n_seeds'])]
        return obj


def recursive_forecast(model, base, h=12, member=None):
    """Forecast h months ahead, feeding each predicted price back in as data.

    Uses the ensemble mean at each step, or a single ensemble member if given.
    Macro series (if the model uses any) are held at their last values.
    """
    b, path = base, []
    for _ in range(h):
        r = model.predict_next(b)
        r = r.mean() if member is None else r[member]
        price = b[TARGET].iloc[-1] * (1 + r)
        path.append(price)
        b = extend_one_month(b, price)
    return pd.Series(path, index=pd.date_range(base.index[-1] + pd.offsets.MonthEnd(1), periods=h, freq='ME'))


def walk_forward(make_model, base, origins, h=12, every=6):
    """Retrain at each origin on data up to it, and test on the months until the next origin.

    Returns:
      one_step: predicted price for every test month (from true data up to the month before)
      errors:   signed % error (predicted vs actual) of recursive forecasts started every
                `every` months, one row per start, one column per horizon 1..h
    """
    price = base[TARGET]
    starts = pd.date_range(origins[0], base.index[-1 - h], freq=f'{every}ME')
    one_step, errors = [], {}
    for i, o in enumerate(origins):
        end = origins[i + 1] if i + 1 < len(origins) else base.index[-1]
        model = make_model().fit(base.loc[:o])
        months = base.loc[o:end].index[1:]
        r = model.predict_one_step(base, months).mean(axis=1)
        one_step.append(price.shift(1).loc[months] * (1 + r))
        for s in starts[(starts >= o) & (starts < end)]:
            path = recursive_forecast(model, base.loc[:s], h)
            actual = price.loc[path.index]
            errors[s] = ((path - actual) / actual * 100).to_numpy()
    errors = pd.DataFrame.from_dict(errors, orient='index', columns=range(1, h + 1))
    return pd.concat(one_step), errors


def summarize(one_step, errors, price, horizons=(3, 6, 12)):
    actual = price.loc[one_step.index]
    e = one_step - actual
    row = {'RMSE_1m ($)': np.sqrt((e ** 2).mean()), 'MAPE_1m (%)': (e.abs() / actual).mean() * 100}
    row.update({f'MAPE_{h}m (%)': errors[h].abs().mean() for h in horizons})
    return row
