"""Time-align the sources into one record per UTC hour.

Every source value is kept in its own ``<source>_<variable>`` column. The fused
column that models consume is derived from those:

* temperature, humidity, pressure, cloud cover: mean of the available sources
* wind: vector mean of the available sources (averaging degrees would be wrong)
* precipitation, pollutants: priority Open-Meteo, then OpenWeather
* AQI: priority AQICN station, then Open-Meteo, then OpenWeather
* UV index, dew point: Open-Meteo only
"""

from __future__ import annotations

import numpy as np
import pandas as pd

SOURCE_COLUMNS = {
    "openmeteo": ["temperature", "humidity", "precipitation", "wind_speed", "wind_dir", "pressure",
                  "cloud_cover", "dew_point", "aqi", "pm2_5", "pm10", "no2", "o3", "so2", "co",
                  "uv_index"],
    "openweather": ["temperature", "humidity", "precipitation", "wind_speed", "wind_dir", "pressure",
                    "cloud_cover", "aqi", "pm2_5", "pm10", "no2", "o3", "so2", "co"],
    "aqicn": ["aqi"],
}
RAW_COLUMNS = [f"{source}_{var}" for source, cols in SOURCE_COLUMNS.items() for var in cols]

MEAN_VARS = ["temperature", "humidity", "pressure", "cloud_cover"]
PRIORITY = {
    "precipitation": ["openmeteo", "openweather"],
    **{v: ["openmeteo", "openweather"] for v in ["pm2_5", "pm10", "no2", "o3", "so2", "co"]},
    "aqi": ["aqicn", "openmeteo", "openweather"],
    "uv_index": ["openmeteo"],
    "dew_point": ["openmeteo"],
}
FUSED_COLUMNS = ["aqi", "temperature", "precipitation", "humidity", "uv_index", "wind_speed",
                 "wind_u", "wind_v", "pressure", "cloud_cover", "dew_point", "pm2_5", "pm10",
                 "no2", "o3", "so2", "co"]
AQI_SOURCE_CODE = {"aqicn": 1.0, "openmeteo": 2.0, "openweather": 3.0}


def wind_components(speed, direction_deg):
    """Meteorological convention: direction is where the wind blows *from*."""
    radians = np.deg2rad(direction_deg)
    return -speed * np.sin(radians), -speed * np.cos(radians)


def wind_direction(u, v):
    return np.mod(np.rad2deg(np.arctan2(-np.asarray(u), -np.asarray(v))), 360.0)


def combine_sources(sources: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Outer-join per-source frames into the wide raw layout."""
    pieces = []
    for source, columns in SOURCE_COLUMNS.items():
        frame = sources.get(source)
        if frame is None or frame.empty:
            continue
        frame = frame[~frame.index.duplicated(keep="last")]
        pieces.append(frame.reindex(columns=columns).add_prefix(f"{source}_"))
    if not pieces:
        return pd.DataFrame(columns=RAW_COLUMNS)
    return pd.concat(pieces, axis=1).sort_index().reindex(columns=RAW_COLUMNS).astype("float64")


def merge_raw(existing: pd.DataFrame, fresh: pd.DataFrame) -> pd.DataFrame:
    """New non-null values win; nulls never erase something already observed."""
    if existing is None or existing.empty:
        return fresh.reindex(columns=RAW_COLUMNS).astype("float64")
    existing = existing.reindex(columns=RAW_COLUMNS).astype("float64")
    if fresh.empty:
        return existing
    fresh = fresh.reindex(columns=RAW_COLUMNS).astype("float64")
    return fresh.combine_first(existing).reindex(columns=RAW_COLUMNS).sort_index()


def fuse(raw: pd.DataFrame) -> pd.DataFrame:
    raw = raw.reindex(columns=RAW_COLUMNS).astype("float64")
    out = pd.DataFrame(index=raw.index)
    for var in MEAN_VARS:
        out[var] = raw[[f"openmeteo_{var}", f"openweather_{var}"]].mean(axis=1)
    for var, order in PRIORITY.items():
        series = raw[f"{order[0]}_{var}"]
        for source in order[1:]:
            series = series.fillna(raw[f"{source}_{var}"])
        out[var] = series

    speeds, us, vs = [], [], []
    for source in ["openmeteo", "openweather"]:
        speed = raw[f"{source}_wind_speed"]
        u, v = wind_components(speed, raw[f"{source}_wind_dir"])
        speeds.append(speed)
        us.append(u)
        vs.append(v)
    out["wind_speed"] = pd.concat(speeds, axis=1).mean(axis=1)
    out["wind_u"] = pd.concat(us, axis=1).mean(axis=1)
    out["wind_v"] = pd.concat(vs, axis=1).mean(axis=1)

    code = pd.Series(np.nan, index=raw.index)
    for source in reversed(PRIORITY["aqi"]):
        code = code.mask(raw[f"{source}_aqi"].notna(), AQI_SOURCE_CODE[source])
    out = out.reindex(columns=FUSED_COLUMNS)
    out["aqi_source"] = code
    return out
