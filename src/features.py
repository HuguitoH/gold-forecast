"""
Feature engineering for gold price forecasting (XAU/USD).

Design principles derived from EDA findings:
    1. No absolute price levels — series is non-stationary (ADF p=0.999).
       Only normalised ratios and log-returns are used as features.
    2. Lag features contribute little — log-returns are near white noise
       (ACF/PACF flat, lag-1 autocorrelation -0.03). Regime features matter more.
    3. Macro assets with 1-day lag — DXY (-0.38) and Silver (+0.77) have
       confirmed correlation with gold. VIX and TLT added for regime context.
    4. Rolling correlation captures regime changes — gold/DXY relationship
       is not constant across time.
    5. Asymmetric momentum — skewness -0.59 confirms downside is heavier.
       Bull/bear ratio captures this asymmetry explicitly.
    6. Cyclic calendar encoding — January and December show stronger returns.

Target: log-return of next day's close (stationary, ADF p=0.000034).
Reconstruction: price_t+1 = close_t × exp(predicted_log_return)
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def build_features(
    ohlcv: pd.DataFrame,
    macro: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    Build feature set from OHLCV data and optional macro assets.

    All features are justified by EDA findings. No redundant or
    absolute-price features included.

    Args:
        ohlcv  — DataFrame with Open, High, Low, Close, Volume columns
        macro  — optional DataFrame with macro asset prices
                 (DXY, Silver, VIX, TLT columns expected)

    Returns:
        DataFrame with all features + target columns.
        Close column is retained for price reconstruction — not a feature.
        Caller is responsible for dropping NaN rows.
    """
    data  = ohlcv[["Open", "High", "Low", "Close", "Volume"]].copy()
    log_c = np.log(data["Close"])
    log_r = log_c.diff()

    # Target — log-return of next day's close
    data["log_return_target"] = log_r.shift(-1)
    data["target"]            = data["Close"].shift(-1)

    # Momentum — normalised log-returns (EDA: non-stationary price → use returns)
    for n in [1, 3, 5, 10, 21]:
        data[f"ret_{n}d"] = log_c.diff(n)

    # Distance from moving averages — normalised ratio (regime indicator)
    for w in [10, 20, 50, 200]:
        sma = data["Close"].rolling(w).mean()
        data[f"dist_sma_{w}"] = (data["Close"] / (sma + 1e-10)) - 1

    # Realised volatility — (EDA: kurtosis 8.94, fat tails, regime matters)
    for w in [5, 20]:
        data[f"vol_realized_{w}d"] = log_r.rolling(w).std()

    # ATR normalised by price — relative volatility, not absolute
    tr = pd.concat([
        data["High"] - data["Low"],
        (data["High"] - data["Close"].shift(1)).abs(),
        (data["Low"]  - data["Close"].shift(1)).abs(),
    ], axis=1).max(axis=1)
    data["atr_rel"] = tr.rolling(14).mean() / (data["Close"] + 1e-10)

    # RSI — already 0-100 normalised, regime indicator
    delta = data["Close"].diff()
    gain  = delta.clip(lower=0).rolling(14).mean()
    loss  = (-delta.clip(upper=0)).rolling(14).mean()
    data["rsi_14"] = 100 - (100 / (1 + gain / (loss + 1e-10)))

    # Asymmetric momentum — bull/bear pressure ratio
    # (EDA: skewness -0.59, downside heavier than upside)
    for w in [5, 10]:
        pos = log_r.clip(lower=0).rolling(w).sum()
        neg = log_r.clip(upper=0).rolling(w).sum().abs()
        data[f"bull_bear_ratio_{w}d"] = pos / (pos + neg + 1e-10)

    # Relative volume — volume vs its own mean (not absolute)
    data["relative_vol"] = data["Volume"] / (data["Volume"].rolling(20).mean() + 1e-10)

    # Cyclic calendar encoding — (EDA: Jan +0.19%/day, Dec +0.11%/day)
    data["month_sin"] = np.sin(2 * np.pi * data.index.month / 12)
    data["month_cos"] = np.cos(2 * np.pi * data.index.month / 12)
    data["day_sin"]   = np.sin(2 * np.pi * data.index.dayofweek / 5)
    data["day_cos"]   = np.cos(2 * np.pi * data.index.dayofweek / 5)

    # Macro features — (EDA: DXY -0.38, Silver +0.77 correlation confirmed)
    # All macro features use 1-day lag to prevent lookahead
    if macro is not None:
        macro_aligned = macro.reindex(data.index).ffill()

        for col in macro_aligned.columns:
            macro_log_r = np.log(macro_aligned[col]).diff()
            col_name    = col.lower()

            # Yesterday's macro return
            data[f"{col_name}_ret_lag1"] = macro_log_r.shift(1)

            # Rolling correlation with gold — captures regime changes
            data[f"{col_name}_corr20"] = log_r.rolling(20).corr(
                macro_log_r.shift(1)
            )

    # Drop OHLCV columns — Close is retained for price reconstruction only
    data = data.drop(columns=["Open", "High", "Low", "Volume"])

    # Clean inf values
    data = data.replace([np.inf, -np.inf], np.nan).ffill().fillna(0)

    return data
