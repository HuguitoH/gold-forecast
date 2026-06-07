"""
Walk-forward prediction pipeline for gold price forecasting.

Walk-forward simulates real trading conditions — the model is
retrained on all available data before each prediction, with
no lookahead into the future.
"""

from __future__ import annotations
import numpy as np
import pandas as pd


def sanitize(df: pd.DataFrame) -> pd.DataFrame:
    """Replace inf/-inf with NaN then forward-fill. XGBoost rejects inf values."""
    return df.replace([np.inf, -np.inf], np.nan).ffill().fillna(0)


def walk_forward_predict(
    train_df: pd.DataFrame,
    test_df:  pd.DataFrame,
    feature_cols: list[str],
    model_cls,
    model_params: dict,
    target_col: str = "log_return_target",
    refit_every: int = 5,
) -> tuple[pd.DataFrame, list]:
    """
    Walk-forward validation — retrain on all available data before each prediction.

    Args:
        train_df     — initial training DataFrame
        test_df      — test DataFrame
        feature_cols — list of feature column names
        model_cls    — model class (XGBRegressor, LGBMRegressor, etc.)
        model_params — model hyperparameters
        target_col   — column name of the target to predict
        refit_every  — retrain every N steps (1 = daily, 5 = weekly)

    Returns:
        results_df — DataFrame with actual and predicted prices
        models     — list of trained models
    """
    full_df      = pd.concat([train_df, test_df])
    test_indices = test_df.index
    predictions  = []
    models       = []

    print(f"Walk-forward ({len(test_indices)} steps, refit every {refit_every} days)...")

    for step, test_date in enumerate(test_indices):
        available = full_df[full_df.index < test_date]

        X_train = sanitize(available[feature_cols])
        y_train = available[target_col]

        valid = ~y_train.isna()
        X_train = X_train[valid]
        y_train = y_train[valid]

        if step % refit_every == 0:
            model = model_cls(**model_params)
            model.fit(X_train, y_train)
            models.append(model)

        X_test     = sanitize(full_df.loc[[test_date], feature_cols])
        pred_log_r = float(model.predict(X_test)[0])

        # Reconstruct price from log-return prediction
        last_close   = full_df.loc[test_date, "Close"]
        pred_price   = last_close * np.exp(pred_log_r)
        actual_price = last_close * np.exp(full_df.loc[test_date, "log_return_target"])

        predictions.append({
            "date":            test_date,
            "actual":          actual_price,
            "predicted":       pred_price,
            "pred_log_return": pred_log_r,
        })

        if (step + 1) % 10 == 0:
            print(f"  Step {step+1:3d}/{len(test_indices)} — {test_date.date()} "
                    f"→ Pred: ${pred_price:.2f} | Actual: ${actual_price:.2f}")

    results_df = pd.DataFrame(predictions).set_index("date").dropna()
    return results_df, models
