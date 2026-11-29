"""Classical machine learning: Ridge regression and Random Forest."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .. import config
from ..features import feature_columns
from .common import Forecaster, clip

RIDGE_ALPHAS = [1.0, 10.0, 100.0, 1000.0]
SELECTION_HOURS = 30 * 24


class SklearnForecaster(Forecaster):
    def __init__(self) -> None:
        self.columns = feature_columns()
        self.models: dict[str, object] = {}

    def _training_data(self, frame, origins, target):
        rows = frame.loc[origins, self.columns + [f"target_{target}"]].dropna()
        y = rows[f"target_{target}"]  # current value of the target is one of the features
        if target in config.DELTA_TARGETS:
            y = y - rows[target]
        return rows[self.columns], y

    def predict(self, frame: pd.DataFrame, origins: pd.DatetimeIndex, target: str) -> np.ndarray:
        rows = frame.loc[origins]
        output = self.models[target].predict(rows[self.columns])
        if target in config.DELTA_TARGETS:
            output = output + rows[target].to_numpy()
        return clip(target, output)

    def keep_only(self, targets: list[str]) -> None:
        self.models = {t: m for t, m in self.models.items() if t in targets}


class RidgeForecaster(SklearnForecaster):
    family = "ridge"

    def fit(self, frame, train_origins, targets) -> None:
        for target in targets:
            x, y = self._training_data(frame, train_origins, target)
            # Pick the penalty on the newest slice of *training* data, never on validation.
            cut = x.index.max() - pd.Timedelta(hours=SELECTION_HOURS)
            head = x.index <= cut - pd.Timedelta(hours=config.HORIZON)
            tail = x.index > cut

            def tail_error(alpha):
                model = make_pipeline(StandardScaler(), Ridge(alpha=alpha)).fit(x[head], y[head])
                return float(np.mean((model.predict(x[tail]) - y[tail]) ** 2))

            alpha = min(RIDGE_ALPHAS, key=tail_error) if head.sum() > 500 else 10.0
            self.models[target] = make_pipeline(StandardScaler(), Ridge(alpha=alpha)).fit(x, y)


class RandomForestForecaster(SklearnForecaster):
    family = "random_forest"

    def __init__(self, n_estimators: int = 100) -> None:
        super().__init__()
        self.n_estimators = n_estimators

    def fit(self, frame, train_origins, targets) -> None:
        for target in targets:
            x, y = self._training_data(frame, train_origins, target)
            model = RandomForestRegressor(
                n_estimators=self.n_estimators, max_depth=14, min_samples_leaf=8,
                max_features=0.33, max_samples=0.7, n_jobs=-1, random_state=42)
            self.models[target] = model.fit(x, y)
