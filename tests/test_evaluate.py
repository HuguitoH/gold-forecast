import numpy as np
import pytest

from src.evaluate import compute_metrics


@pytest.fixture
def perfect():
    y = np.array([4500.0, 4600.0, 4700.0, 4800.0])
    return y, y.copy()


@pytest.fixture
def imperfect():
    y_true = np.array([4500.0, 4600.0, 4700.0, 4800.0])
    y_pred = np.array([4520.0, 4580.0, 4710.0, 4790.0])
    return y_true, y_pred


class TestComputeMetrics:

    def test_perfect_r2_is_one(self, perfect):
        y_true, y_pred = perfect
        result = compute_metrics(y_true, y_pred, "Test")
        assert result["r2"] == pytest.approx(1.0)

    def test_perfect_errors_are_zero(self, perfect):
        y_true, y_pred = perfect
        result = compute_metrics(y_true, y_pred, "Test")
        assert result["rmse"] == pytest.approx(0.0)
        assert result["mae"]  == pytest.approx(0.0)
        assert result["mape"] == pytest.approx(0.0)

    def test_all_keys_present(self, imperfect):
        y_true, y_pred = imperfect
        result = compute_metrics(y_true, y_pred, "XGBoost")
        assert set(result.keys()) == {"model", "rmse", "mae", "mape", "r2", "accuracy"}

    def test_accuracy_is_100_minus_mape(self, imperfect):
        y_true, y_pred = imperfect
        result = compute_metrics(y_true, y_pred, "XGBoost")
        assert result["accuracy"] == pytest.approx(100 - result["mape"])

    def test_model_name_stored(self, imperfect):
        y_true, y_pred = imperfect
        result = compute_metrics(y_true, y_pred, "XGBoost")
        assert result["model"] == "XGBoost"

    def test_rmse_greater_than_mae(self, imperfect):
        y_true, y_pred = imperfect
        result = compute_metrics(y_true, y_pred, "Test")
        assert result["rmse"] >= result["mae"]
