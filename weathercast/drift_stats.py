"""Data-drift score and its calibrated threshold.

Score: Wasserstein distance between the last 7 days of a variable and the
training data from the same time of year, divided by the variable's training
standard deviation. A season-matched reference avoids reporting "drift" merely
because November is cooler than June.

Threshold: the 95th percentile of the same score computed on weekly windows
inside the training data (never comparing a window with itself), so a variable
that is naturally volatile needs a larger shift before it counts.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance

from . import config

SEASON_HALF_WIDTH_DAYS = 30
MIN_REFERENCE_ROWS = 500
FALLBACK_REFERENCE_H = 60 * 24
EXCLUSION_DAYS = 7


def seasonal_reference(reference: pd.DataFrame, window_start: pd.Timestamp,
                       window_end: pd.Timestamp) -> pd.DataFrame:
    middle = window_start + (window_end - window_start) / 2
    doy = reference.index.day_of_year.to_numpy()
    distance = np.abs(doy - middle.day_of_year)
    distance = np.minimum(distance, 365 - distance)
    margin = pd.Timedelta(days=EXCLUSION_DAYS)
    outside = (reference.index < window_start - margin) | (reference.index > window_end + margin)
    seasonal = reference.loc[(distance <= SEASON_HALF_WIDTH_DAYS) & outside]
    if len(seasonal) >= MIN_REFERENCE_ROWS:
        return seasonal
    return reference.loc[reference.index < window_start].iloc[-FALLBACK_REFERENCE_H:]


def drift_score(live: pd.Series, reference: pd.Series, scale: float) -> float:
    live, reference = live.dropna(), reference.dropna()
    if len(live) < 24 or len(reference) < 24:
        return float("nan")
    return float(wasserstein_distance(live, reference) / max(scale, 1e-6))


def scales(reference: pd.DataFrame) -> dict:
    return {column: float(reference[column].std()) for column in reference.columns}


def calibrate_thresholds(reference: pd.DataFrame, step_h: int = 24) -> dict:
    spread = scales(reference)
    window = pd.Timedelta(hours=config.DATA_DRIFT_WINDOW_H - 1)
    results: dict[str, list] = {column: [] for column in reference.columns}
    end = reference.index.min() + window
    while end <= reference.index.max():
        start = end - window
        live = reference.loc[start:end]
        base = seasonal_reference(reference, start, end)
        for column in reference.columns:
            score = drift_score(live[column], base[column], spread[column])
            if np.isfinite(score):
                results[column].append(score)
        end += pd.Timedelta(hours=step_h)
    return {
        column: max(float(np.quantile(values, 0.95)), config.DATA_DRIFT_MIN_THRESHOLD)
        if values else config.DATA_DRIFT_MIN_THRESHOLD
        for column, values in results.items()
    }
