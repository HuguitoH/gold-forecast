"""
Model evaluation metrics for gold price forecasting.
"""

from __future__ import annotations
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    name: str,
) -> dict:
    """
    Compute regression metrics on price predictions.

    Returns:
        model, rmse, mae, mape, r2, accuracy
    """
    mask = y_true != 0
    mape = float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)

    metrics = {
        "model":    name,
        "rmse":     round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 4),
        "mae":      round(float(mean_absolute_error(y_true, y_pred)), 4),
        "mape":     round(mape, 4),
        "r2":       round(float(r2_score(y_true, y_pred)), 4),
        "accuracy": round(100 - mape, 4),
    }

    print(
        f"{name:<16} RMSE={metrics['rmse']:>8.2f}  "
        f"MAE={metrics['mae']:>8.2f}  "
        f"MAPE={metrics['mape']:>6.2f}%  "
        f"R²={metrics['r2']:.4f}"
    )

    return metrics
