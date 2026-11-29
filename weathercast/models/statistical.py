"""Statistical family: SARIMAX on the 24-hour change, with exogenous regressors.

For each target y, with the seasonal difference d(t) = y(t) - y(t-24):

    d(t) = b'x(t) + e(t),   e(t) ~ SARIMA(2,0,1)(0,0,1)[24]

which is SARIMAX(2,0,1)(0,1,1)[24] with the differencing done beforehand to keep
the state vector small. x(t) measures how unusual conditions were 24 hours
earlier compared with the preceding week, so the model can pull a forecast back
towards the recent level. Every regressor for hour t+24 is known at hour t.

Parameters are estimated on a recent training window. Forecasts from many origins
come from one Kalman filter pass: the one-step-ahead state at each origin is
propagated 23 further steps through the transition matrix.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

from .. import config
from .common import Forecaster, clip

FIT_HOURS = 60 * 24
# History run through the filter before the first origin so the state has settled.
BURN_IN_HOURS = 30 * 24
WEEK = 168
ORDER = (2, 0, 1)
SEASONAL_ORDER = (0, 0, 1, 24)


def _exog(values: pd.Series) -> pd.DataFrame:
    """Regressors for every hour of ``values`` and for the 24 hours after it."""
    index = pd.date_range(values.index[0], values.index[-1] + pd.Timedelta(hours=config.HORIZON),
                          freq="h")
    lag = values.reindex(index).shift(config.HORIZON)
    week = lag.rolling(WEEK, min_periods=1).mean()
    day = lag.rolling(24, min_periods=1).mean()
    columns = {"hour_vs_week": lag - week, "day_vs_week": day - week}
    return pd.DataFrame(columns, index=index).fillna(0.0)


class SarimaxForecaster(Forecaster):
    family = "sarimax"

    def __init__(self, fit_hours: int = FIT_HOURS) -> None:
        self.fit_hours = fit_hours
        self.params: dict[str, np.ndarray] = {}
        self.scales: dict[str, float] = {}

    def _series(self, frame: pd.DataFrame, target: str) -> pd.Series:
        return frame[target].ffill().bfill()

    def _design(self, frame: pd.DataFrame, target: str, start, end) -> tuple:
        """Scaled difference for ``start..end`` and regressors up to ``end + 24h``."""
        scale = self.scales[target]
        history = self._series(frame, target).loc[
            start - pd.Timedelta(hours=WEEK + config.HORIZON):end]
        change = (history - history.shift(config.HORIZON)).loc[start:].fillna(0.0) / scale
        return change, _exog(history).loc[change.index[0]:] / scale

    def _model(self, y: np.ndarray, x: np.ndarray) -> SARIMAX:
        return SARIMAX(y, exog=x, order=ORDER, seasonal_order=SEASONAL_ORDER, trend="n",
                       enforce_stationarity=True, enforce_invertibility=True)

    def fit(self, frame, train_origins, targets) -> None:
        end = train_origins.max()
        start = max(end - pd.Timedelta(hours=self.fit_hours - 1),
                    frame.index.min() + pd.Timedelta(hours=config.HORIZON))
        for target in targets:
            series = self._series(frame, target)
            spread = float((series - series.shift(config.HORIZON)).loc[start:end].std())
            self.scales[target] = spread or float(series.loc[:end].std()) or 1.0
            change, x = self._design(frame, target, start, end)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                # Standard errors are not used, and estimating them dominates run time.
                result = self._model(change.to_numpy(), x.loc[change.index].to_numpy()).fit(
                    disp=False, maxiter=50, method="lbfgs", cov_type="none")
            self.params[target] = np.asarray(result.params)

    def components(self, frame, origins, target) -> tuple:
        """Split each predicted change into the regression and error-memory parts."""
        start = max(origins.min() - pd.Timedelta(hours=BURN_IN_HOURS),
                    frame.index.min() + pd.Timedelta(hours=config.HORIZON))
        change, x = self._design(frame, target, start, origins.max())
        model = self._model(change.to_numpy(), x.loc[change.index].to_numpy())
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            filtered = model.filter(self.params[target]).filter_results
        transition = filtered.transition[:, :, 0]
        design = filtered.design[:, :, 0]
        # predicted_state[:, i + 1] is the state at hour i+1 given data up to hour i.
        states = filtered.predicted_state[:, change.index.get_indexer(origins) + 1]
        states = np.linalg.matrix_power(transition, config.HORIZON - 1) @ states
        regressors = x.loc[origins + pd.Timedelta(hours=config.HORIZON)]
        beta = self.params[target][: x.shape[1]]
        return regressors, beta, (design @ states)[0], self.scales[target]

    def predict(self, frame: pd.DataFrame, origins: pd.DatetimeIndex, target: str) -> np.ndarray:
        regressors, beta, memory, scale = self.components(frame, origins, target)
        change = (regressors.to_numpy() @ beta + memory) * scale
        current = self._series(frame, target).loc[origins].to_numpy()
        return clip(target, current + change)

    def keep_only(self, targets: list[str]) -> None:
        self.params = {t: p for t, p in self.params.items() if t in targets}
        self.scales = {t: s for t, s in self.scales.items() if t in targets}
