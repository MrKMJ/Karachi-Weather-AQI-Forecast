"""Feature engineering shared by back-fill, hourly ingestion and inference.

A row at hour ``t`` holds only information available at ``t``. Its targets are
the observations at ``t + 24h``; the newest 24 rows therefore have no target and
are exactly the rows used to forecast the next 24 hours.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config
from .fusion import FUSED_COLUMNS, fuse
from .impute import impute

LAGS = [1, 3, 6, 12, 24, 48]
WINDOWS = [3, 6, 24]
HISTORY_VARS = ["aqi", "pm2_5", "temperature", "humidity", "precipitation", "uv_index",
                "wind_speed", "wind_u", "wind_v", "pressure"]
TIME_FEATURES = ["hour", "day", "month", "day_of_week", "hour_sin", "hour_cos", "doy_sin", "doy_cos"]
WARMUP_H = max(LAGS)


def feature_columns() -> list[str]:
    columns = list(FUSED_COLUMNS) + ["rain"]
    for var in HISTORY_VARS:
        columns += [f"{var}_lag{lag}" for lag in LAGS]
        columns += [f"{var}_mean{w}" for w in WINDOWS]
        columns += [f"{var}_std24", f"{var}_change1", f"{var}_change3", f"{var}_change24"]
    columns += ["precipitation_sum24"]
    return columns + TIME_FEATURES


def target_columns() -> list[str]:
    return [f"target_{t}" for t in config.TARGETS]


def all_columns() -> list[str]:
    return feature_columns() + ["imputed_fraction"] + target_columns()


def time_features(index: pd.DatetimeIndex) -> pd.DataFrame:
    local = index.tz_convert(config.TIMEZONE)
    hour = local.hour.to_numpy(dtype="float64")
    doy = local.day_of_year.to_numpy(dtype="float64")
    return pd.DataFrame(
        {
            "hour": hour,
            "day": local.day.to_numpy(dtype="float64"),
            "month": local.month.to_numpy(dtype="float64"),
            "day_of_week": local.day_of_week.to_numpy(dtype="float64"),
            "hour_sin": np.sin(2 * np.pi * hour / 24),
            "hour_cos": np.cos(2 * np.pi * hour / 24),
            "doy_sin": np.sin(2 * np.pi * doy / 365.25),
            "doy_cos": np.cos(2 * np.pi * doy / 365.25),
        },
        index=index,
    )


def build_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Raw per-source table (UTC hourly index) -> feature table with targets."""
    if raw.empty:
        return pd.DataFrame(columns=all_columns())
    data = impute(fuse(raw))
    data["rain"] = (data["precipitation"] >= config.RAIN_THRESHOLD_MM).astype("float64")

    new: dict[str, pd.Series] = {}
    for var in HISTORY_VARS:
        series = data[var]
        for lag in LAGS:
            new[f"{var}_lag{lag}"] = series.shift(lag)
        for window in WINDOWS:
            new[f"{var}_mean{window}"] = series.rolling(window, min_periods=window).mean()
        new[f"{var}_std24"] = series.rolling(24, min_periods=24).std()
        for step in (1, 3, 24):
            new[f"{var}_change{step}"] = series - series.shift(step)
    new["precipitation_sum24"] = data["precipitation"].rolling(24, min_periods=24).sum()

    flag_columns = [f"{c}_imputed" for c in FUSED_COLUMNS]
    new["imputed_fraction"] = data[flag_columns].mean(axis=1)

    for target in config.TARGETS:
        source = "precipitation" if target == "rain" else target
        observed = data[target].where(data[f"{source}_imputed"] == 0)
        new[f"target_{target}"] = observed.shift(-config.HORIZON)

    out = pd.concat([data[FUSED_COLUMNS + ["rain"]], pd.DataFrame(new, index=data.index),
                     time_features(data.index)], axis=1)
    out = out.iloc[WARMUP_H:]
    # Rows still lacking history (for example before a source ever reported) are unusable.
    out = out.dropna(subset=feature_columns())
    return out[all_columns()].astype("float64")


def observed_values(raw: pd.DataFrame) -> pd.DataFrame:
    """Fused observations without imputation, used to score matured forecasts."""
    data = fuse(raw)
    data["rain"] = (data["precipitation"] >= config.RAIN_THRESHOLD_MM).astype("float64")
    data.loc[data["precipitation"].isna(), "rain"] = np.nan
    return data
