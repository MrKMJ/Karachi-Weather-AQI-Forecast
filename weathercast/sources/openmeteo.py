"""Open-Meteo (no API key): hourly history back-fill, recent hours and UV index.

These values come from numerical weather / atmospheric composition models
(reanalysis and short-range analysis), not from a physical station. Only hours
up to "now" are returned, so provider forecasts never leak into observations.
"""

from __future__ import annotations

import pandas as pd

from .. import config
from ..utils import get_json, utcnow

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
AIR_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"

WEATHER_VARS = {
    "temperature_2m": "temperature",
    "relative_humidity_2m": "humidity",
    "precipitation": "precipitation",
    "wind_speed_10m": "wind_speed",
    "wind_direction_10m": "wind_dir",
    "pressure_msl": "pressure",
    "cloud_cover": "cloud_cover",
    "dew_point_2m": "dew_point",
}
AIR_VARS = {
    "us_aqi": "aqi",
    "pm2_5": "pm2_5",
    "pm10": "pm10",
    "nitrogen_dioxide": "no2",
    "ozone": "o3",
    "sulphur_dioxide": "so2",
    "carbon_monoxide": "co",
    "uv_index": "uv_index",
}
# The forecast API serves recent hours; older data comes from the archive. The
# forecast API accepts past_days up to 92 but returned nulls beyond about 60 days,
# so the hand-over point is kept well inside that, with an overlap.
RECENT_DAYS = 30
OVERLAP_DAYS = 5


def _frame(payload: dict, mapping: dict) -> pd.DataFrame:
    hourly = payload["hourly"]
    index = pd.to_datetime(hourly["time"], utc=True)
    data = {new: pd.to_numeric(pd.Series(hourly[old]), errors="coerce").to_numpy(dtype="float64")
            for old, new in mapping.items()}
    return pd.DataFrame(data, index=index)


def _base(mapping: dict) -> dict:
    return {
        "latitude": config.LATITUDE,
        "longitude": config.LONGITUDE,
        "hourly": ",".join(mapping),
        "timezone": "UTC",
    }


def fetch_weather(start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    now = utcnow()
    frames = []
    recent_start = (now - pd.Timedelta(days=RECENT_DAYS)).normalize()
    if start < recent_start:
        archive_end = min(end, recent_start + pd.Timedelta(days=OVERLAP_DAYS))
        params = _base(WEATHER_VARS) | {
            "wind_speed_unit": "ms",
            "start_date": start.strftime("%Y-%m-%d"),
            "end_date": archive_end.strftime("%Y-%m-%d"),
        }
        frames.append(_frame(get_json(ARCHIVE_URL, params), WEATHER_VARS))
    if end >= recent_start:
        past = max(1, (now.normalize() - max(start, recent_start).normalize()).days + 1)
        params = _base(WEATHER_VARS) | {
            "wind_speed_unit": "ms",
            "past_days": min(past, RECENT_DAYS + 1),
            "forecast_days": 1,
        }
        frames.append(_frame(get_json(FORECAST_URL, params), WEATHER_VARS))
    combined = frames[0]
    for newer in frames[1:]:  # recent values win; the archive fills anything they lack
        combined = newer.combine_first(combined)
    return _trim(combined, start, min(end, now))


def fetch_air(start: pd.Timestamp, end: pd.Timestamp, chunk_days: int = 180) -> pd.DataFrame:
    now = utcnow()
    end = min(end, now)
    frames = []
    cursor = start.normalize()
    while cursor <= end:
        stop = min(cursor + pd.Timedelta(days=chunk_days - 1), end.normalize())
        params = _base(AIR_VARS) | {
            "start_date": cursor.strftime("%Y-%m-%d"),
            "end_date": stop.strftime("%Y-%m-%d"),
        }
        frames.append(_frame(get_json(AIR_URL, params), AIR_VARS))
        cursor = stop + pd.Timedelta(days=1)
    return _trim(pd.concat(frames), start, end)


def _trim(frame: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    frame = frame[~frame.index.duplicated(keep="last")].sort_index()
    frame = frame.loc[(frame.index >= start.floor("h")) & (frame.index <= end.floor("h"))]
    return frame.dropna(how="all")
