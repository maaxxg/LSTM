# LSTM
LSTM model to predict house prices in the US

## Data
The Zillow house price file (~95 MB) is not in the repo. Download it before running `02_processing`:

```
python data/download_data.py            # missing files only
python data/download_data.py --refresh  # re-download everything for the latest data
```

`03_model` and `04_Future` only need `data/processed/monthly.csv`, which is in the repo.

## Layout
- `notebooks/` – `02_processing` → `03_model` → `04_Future`; shared code in `common.py` and `forecasting.py`; `walk_forward.py` compares all models
- `data/raw/` – source data (FRED series tracked, Zillow downloaded)
- `models/` – trained LSTM ensemble, scalers and forecast error ranges
- `results/` – walk-forward comparison of models
- `docs/` – article, thesis and presentation
