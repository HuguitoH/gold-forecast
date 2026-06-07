import numpy as np
import pandas as pd
import pytest

from src.features import build_features


@pytest.fixture
def ohlcv() -> pd.DataFrame:
    """Synthetic daily OHLCV data — 300 days."""
    idx   = pd.date_range("2020-01-01", periods=300, freq="B")
    close = 1800 + np.cumsum(np.random.default_rng(42).normal(0, 10, 300))
    high  = close + np.abs(np.random.default_rng(1).normal(0, 5, 300))
    low   = close - np.abs(np.random.default_rng(2).normal(0, 5, 300))
    return pd.DataFrame({
        "Open":   close * 0.999,
        "High":   high,
        "Low":    low,
        "Close":  close,
        "Volume": np.random.default_rng(3).integers(1000, 5000, 300).astype(float),
    }, index=idx)


@pytest.fixture
def macro(ohlcv) -> pd.DataFrame:
    """Synthetic macro data aligned to OHLCV index."""
    return pd.DataFrame({
        "DXY":    100 + np.cumsum(np.random.default_rng(4).normal(0, 0.1, len(ohlcv))),
        "Silver": 25  + np.cumsum(np.random.default_rng(5).normal(0, 0.2, len(ohlcv))),
    }, index=ohlcv.index)


class TestBuildFeatures:

    def test_returns_dataframe(self, ohlcv):
        out = build_features(ohlcv)
        assert isinstance(out, pd.DataFrame)

    def test_target_columns_present(self, ohlcv):
        out = build_features(ohlcv)
        assert "log_return_target" in out.columns
        assert "target" in out.columns

    def test_no_absolute_price_features(self, ohlcv):
        out = build_features(ohlcv).dropna()
        forbidden = ["Open", "High", "Low", "Volume"]
        for col in forbidden:
            assert col not in out.columns, f"Absolute price column found: {col}"

    def test_close_retained_for_reconstruction(self, ohlcv):
        out = build_features(ohlcv)
        assert "Close" in out.columns

    def test_no_inf_values(self, ohlcv):
        out = build_features(ohlcv).dropna()
        assert not np.isinf(out.select_dtypes(include=np.number).values).any()

    def test_momentum_features_present(self, ohlcv):
        out = build_features(ohlcv)
        for n in [1, 3, 5, 10, 21]:
            assert f"ret_{n}d" in out.columns

    def test_volatility_features_present(self, ohlcv):
        out = build_features(ohlcv)
        assert "vol_realized_5d"  in out.columns
        assert "vol_realized_20d" in out.columns
        assert "atr_rel"          in out.columns

    def test_macro_features_added(self, ohlcv, macro):
        out = build_features(ohlcv, macro).dropna()
        assert "dxy_ret_lag1"    in out.columns
        assert "silver_ret_lag1" in out.columns
        assert "dxy_corr20"      in out.columns

    def test_macro_lag_prevents_leakage(self, ohlcv, macro):
        out      = build_features(ohlcv, macro)
        mac_ret  = np.log(macro["DXY"]).diff()
        expected = mac_ret.shift(1)

        # Check a specific row where both have values
        idx = out.index[5]
        assert out.loc[idx, "dxy_ret_lag1"] == pytest.approx(expected.loc[idx])

    def test_does_not_mutate_input(self, ohlcv):
        original_cols = ohlcv.columns.tolist()
        build_features(ohlcv)
        assert ohlcv.columns.tolist() == original_cols
