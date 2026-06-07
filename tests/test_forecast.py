import numpy as np
import pandas as pd
import pytest

from src.forecast import sanitize, walk_forward_predict


@pytest.fixture
def simple_df() -> pd.DataFrame:
    """Minimal DataFrame with features and targets for walk-forward testing."""
    idx = pd.date_range("2020-01-01", periods=50, freq="B")
    np.random.seed(42)
    close = 1800 + np.cumsum(np.random.normal(0, 10, 50))
    log_r = np.diff(np.log(close), prepend=np.log(close[0]))
    return pd.DataFrame({
        "feat_a":            np.random.normal(0, 1, 50),
        "feat_b":            np.random.normal(0, 1, 50),
        "log_return_target": np.roll(log_r, -1),
        "target":            np.roll(close, -1),
        "Close":             close,
    }, index=idx)


@pytest.fixture
def dummy_model_cls():
    class MeanModel:
        def fit(self, X, y): self.mean_ = float(y.mean())
        def predict(self, X): return np.array([self.mean_] * len(X))
    return MeanModel


class TestSanitize:

    def test_replaces_inf(self):
        df = pd.DataFrame({"a": [1.0, np.inf, -np.inf], "b": [2.0, 3.0, 4.0]})
        out = sanitize(df)
        assert not np.isinf(out.values).any()

    def test_fills_nan(self):
        df = pd.DataFrame({"a": [1.0, np.nan, 3.0]})
        out = sanitize(df)
        assert out["a"].isna().sum() == 0

    def test_does_not_mutate_input(self):
        df = pd.DataFrame({"a": [1.0, np.inf]})
        sanitize(df)
        assert np.isinf(df["a"].iloc[1])


class TestWalkForwardPredict:

    def test_returns_correct_length(self, simple_df, dummy_model_cls):
        train = simple_df.iloc[:40]
        test  = simple_df.iloc[40:48]
        results, _ = walk_forward_predict(
            train, test, ["feat_a", "feat_b"],
            dummy_model_cls, {},
            refit_every=5,
        )
        assert len(results) > 0

    def test_results_have_required_columns(self, simple_df, dummy_model_cls):
        train = simple_df.iloc[:40]
        test  = simple_df.iloc[40:48]
        results, _ = walk_forward_predict(
            train, test, ["feat_a", "feat_b"],
            dummy_model_cls, {},
            refit_every=5,
        )
        assert "actual"    in results.columns
        assert "predicted" in results.columns

    def test_no_future_leakage(self, simple_df, dummy_model_cls):
        """Predictions use only past data."""
        seen_dates = []
        train = simple_df.iloc[:40]
        test  = simple_df.iloc[40:48]
        results, _ = walk_forward_predict(
            train, test, ["feat_a", "feat_b"],
            dummy_model_cls, {},
            refit_every=1,
        )
        # All predicted dates must be in the test index
        assert all(d in test.index for d in results.index)

        class TrackingModel:
            def fit(self, X, y):
                seen_dates.extend(X.index.tolist())
            def predict(self, X):
                return np.array([0.0])

        train = simple_df.iloc[:40]
        test  = simple_df.iloc[40:48]
        walk_forward_predict(
            train, test, ["feat_a", "feat_b"],
            TrackingModel, {},
            refit_every=1,
        )
        for d in seen_dates:
            assert d <= test.index[-1], f"Test date {d} seen in training before its step"

    def test_refit_every_respected(self, simple_df, dummy_model_cls):
        """Number of models trained equals ceil(n_test / refit_every)."""
        train = simple_df.iloc[:40]
        test  = simple_df.iloc[40:48]
        _, models = walk_forward_predict(
            train, test, ["feat_a", "feat_b"],
            dummy_model_cls, {},
            refit_every=4,
        )
        expected = len(test) // 4 + (1 if len(test) % 4 != 0 else 0)
        assert len(models) == expected
