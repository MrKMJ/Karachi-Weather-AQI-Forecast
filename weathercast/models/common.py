"""Contract shared by all forecasting models.

``frame`` is the hourly feature table on a gap-free index. A model is asked to
forecast from a set of *origin* rows; the prediction for origin ``t`` refers to
``t + 24h`` and may use only rows up to and including ``t``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .. import config


def clip(target: str, values: np.ndarray) -> np.ndarray:
    low, high = config.CLIP_RANGES[target]
    if low is None and high is None:
        return values
    return np.clip(values, low, high)


def naive_forecast(frame: pd.DataFrame, origins: pd.DatetimeIndex, target: str) -> np.ndarray:
    """Persistence: the value observed 24 hours before the forecast time."""
    return frame.loc[origins, target].to_numpy(dtype="float64")


class Forecaster:
    family: str = ""

    def fit(self, frame: pd.DataFrame, train_origins: pd.DatetimeIndex, targets: list[str]) -> None:
        raise NotImplementedError

    def predict(self, frame: pd.DataFrame, origins: pd.DatetimeIndex, target: str) -> np.ndarray:
        raise NotImplementedError

    def keep_only(self, targets: list[str]) -> None:
        """Drop fitted objects for other targets to keep the stored model small."""
