# Gold Price Forecast — XAU/USD

![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-3.2-red)
![yfinance](https://img.shields.io/badge/yfinance-live-green)
![Plotly](https://img.shields.io/badge/Plotly-6.x-purple?logo=plotly&logoColor=white)
![CI](https://github.com/HuguitoH/gold-forecast/actions/workflows/ci.yml/badge.svg)
[![Streamlit](https://img.shields.io/badge/Streamlit-Live-FF4B4B?logo=streamlit&logoColor=white)](https://gold-forecast-ml.streamlit.app)

Daily gold futures (GC=F) price forecasting using XGBoost walk-forward validation.
Features derived directly from EDA findings — no absolute price levels, only
normalised ratios and log-returns. Live price feed via yfinance.

**Test RMSE: $114.30 · R²: 0.80 · Accuracy: 98.2%**
Train: 2015–2026 · Test: Feb–Mar 2026 · 40 days

---

## App

Live at **[gold-forecast-ml.streamlit.app](https://gold-forecast-ml.streamlit.app/)**

Four pages:

**Forecast** — real-time gold price from yfinance, next-day prediction with
Bullish/Bearish/Neutral signal, macro snapshot (DXY, Silver, VIX, TLT).
Auto-refreshes every 5 minutes.

**Model Analysis** — forecast vs actual on the test period, error distribution,
SHAP feature importance, model comparison table.

**Backtest** — simple long/short directional strategy vs buy-and-hold.
Signal generated from predicted log-return direction.

**Macro Context** — live macro assets normalised to base 100, rolling 30-day
correlation with gold confirming EDA findings.

---

## Results

| Model       | RMSE ($)   | MAE ($)   | MAPE (%) | R²       | Accuracy   |
| ----------- | ---------- | --------- | -------- | -------- | ---------- |
| **XGBoost** | **114.30** | **89.71** | **1.84** | **0.80** | **98.16%** |
| LightGBM    | 114.71     | 89.38     | 1.84     | 0.80     | 98.16%     |

XGBoost and LightGBM are statistically equivalent. XGBoost selected for
production — better SHAP integration and ecosystem maturity.

**Progression from baseline to production:**

| Version                              | RMSE     | R²       |
| ------------------------------------ | -------- | -------- |
| Baseline (price target, v1 features) | $158     | 0.63     |
| Log-return target, v1 features       | $139     | 0.71     |
| Opción A original (log-return)       | $129     | 0.74     |
| **EDA-justified features (v2)**      | **$114** | **0.80** |

The $44 improvement from $158 to $114 comes entirely from feature quality —
removing absolute price levels and using only EDA-justified normalised features.

> [!Note]
> Log-returns are stationary (ADF p=0.000034) while the price series has a unit root
> (ADF p=0.999). Predicting price levels directly causes distribution shift —
> training on $1,500 gold and generalising to $5,000 gold.
> Reconstruction: price_t+1 = Close_t × exp(predicted_log_return)

---

## Project Structure

```
gold-forecast/
├── app.py                          # Streamlit — live forecast + macro snapshot
├── pages/
│   ├── 01_Analysis.py              # Model analysis + SHAP
│   ├── 02_Backtest.py              # Directional strategy vs buy-and-hold
│   └── 03_Macro.py                 # Live macro context + rolling correlation
├── notebooks/
│   ├── 01_eda.ipynb                # Stationarity, correlation, seasonality
│   └── 02_modelling.ipynb          # Walk-forward, model comparison, SHAP
├── src/
│   ├── features.py                 # build_features() — 28 EDA-justified features
│   ├── forecast.py                 # walk_forward_predict(), sanitize()
│   └── evaluate.py                 # compute_metrics()
├── tests/
│   ├── test_features.py
│   ├── test_forecast.py
│   └── test_evaluate.py
├── icons/
├── models/
│   ├── xgb_bundle.pkl              # XGBoost + SHAP importance + metrics
│   ├── model_comparison.csv
│   └── test_results.csv
└── pyproject.toml
```

### Why this structure?

**`src/`** — three modules with single responsibilities. The notebooks import
from `src/` and only orchestrate — no business logic inline.

**`tests/`** — 23 unit tests, 99% coverage. Pure unit tests with synthetic
fixtures — no dependency on live yfinance data.

**Two notebooks, one direction** — notebook 01 exports `eda_summary.json`,
notebook 02 imports it and exports trained models.

---

## Notebook 01 — EDA

Key findings that directly shaped feature engineering:

**Non-stationary price** (ADF p=0.999) → target must be log-return, not price.

**Near white noise returns** (ACF/PACF flat) → pure lag features contribute little.
Regime features (volatility, trend strength) carry more signal.

**Fat tails** (kurtosis 8.94, skewness -0.59) → volatility regime is the
dominant predictor. `atr_rel` and `vol_realized` rank #1 and #2 in SHAP.

**Macro correlations** — DXY (-0.38), Silver (+0.77) confirmed →
`dxy_ret_lag1`, `silver_ret_lag1` included as features with 1-day lag.

**Seasonality** — January (+0.19%/day) and December (+0.11%/day) are strongest →
cyclic sin/cos calendar encoding included.

---

## Notebook 02 — Modelling

**Walk-forward validation** — retrain on all available data before each daily
prediction. No data from the future ever enters training. `refit_every=1` —
daily retraining for maximum freshness.

**Feature design principle** — no absolute price levels. Only normalised ratios
and log-returns. A model trained on $1,500 gold must generalise to $5,000 gold.
28 features, all EDA-justified.

**SHAP top features:**

1. `atr_rel` — realised volatility regime (dominant signal)
2. `vol_realized_5d` — short-term volatility
3. `ret_1d` — previous day's return
4. `silver_ret_lag1` — silver's previous day return
5. `dxy_ret_lag1` — dollar index previous day return

---

## Stack

- Python 3.12
- XGBoost, LightGBM, scikit-learn
- yfinance — live data feed
- SHAP — feature importance
- Plotly — interactive visualisations
- pandas, numpy, statsmodels
- Streamlit — 4-page live dashboard
- pytest + pytest-cov — 23 unit tests, 99% coverage

---

## Run Locally

```bash
git clone https://github.com/HuguitoH/gold-forecast
cd gold-forecast
uv venv && source .venv/bin/activate
uv pip install -e ".[dev]"

# Run tests
pytest

# Run notebooks in order
# notebooks/01_eda.ipynb
# notebooks/02_modelling.ipynb

# Run the app — fetches live data automatically
streamlit run app.py
```

> [!TIP]
> Run the notebooks before launching the app — they export the model PKLs
> and test_results.csv that the app depends on.

---

## Known Limitations

> [!WARNING]
> This model is trained on historical GC=F futures data.
> Past performance does not guarantee future results.
> Not financial advice.

- Only 40 test days — results may not generalise to other market regimes
- Extreme moves (kurtosis 8.94) are structurally unpredictable — 3 days with error >$200 in the test period
- Low RMSE does not imply directional accuracy — the backtest reflects this
- Model does not incorporate fundamental data (COT positioning, real rates, macro surprises)
