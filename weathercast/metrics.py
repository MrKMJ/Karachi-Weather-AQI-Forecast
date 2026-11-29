"""Regression metrics and the circular error used for wind direction."""

from __future__ import annotations

import numpy as np


def regression_scores(actual, predicted) -> dict:
    actual = np.asarray(actual, dtype="float64")
    predicted = np.asarray(predicted, dtype="float64")
    mask = np.isfinite(actual) & np.isfinite(predicted)
    n = int(mask.sum())
    if n == 0:
        return {"rmse": np.nan, "mae": np.nan, "r2": np.nan, "n": 0}
    error = predicted[mask] - actual[mask]
    spread = float(np.sum((actual[mask] - actual[mask].mean()) ** 2))
    # R² is undefined when the truth never varies (e.g. a completely dry window).
    r2 = 1.0 - float(np.sum(error ** 2)) / spread if spread > 1e-12 else np.nan
    return {"rmse": float(np.sqrt(np.mean(error ** 2))), "mae": float(np.mean(np.abs(error))),
            "r2": r2, "n": n}


def circular_mae(actual_deg, predicted_deg) -> float:
    difference = np.abs((np.asarray(predicted_deg) - np.asarray(actual_deg) + 180.0) % 360.0 - 180.0)
    difference = difference[np.isfinite(difference)]
    return float(difference.mean()) if difference.size else float("nan")
