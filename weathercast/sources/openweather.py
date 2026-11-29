"""OpenWeather free tier: current weather and air-pollution history."""

from __future__ import annotations

import math

import pandas as pd

from .. import config
from ..utils import get_json, utcnow
from .aqi import us_aqi

WEATHER_URL = "https://api.openweathermap.org/data/2.5/weather"
POLLUTION_URL = "https://api.openweathermap.org/data/2.5/air_pollution/history"


def enabled() -> bool:
    return bool(config.OPENWEATHER_API_KEY)


def _params(**extra) -> dict:
    return {"lat": config.LATITUDE, "lon": config.LONGITUDE, "appid": config.OPENWEATHER_API_KEY} | extra


def parse_current(payload: dict) -> pd.DataFrame:
    main = payload.get("main", {})
    wind = payload.get("wind", {})
    observed = pd.to_datetime(payload["dt"], unit="s", utc=True)
    if utcnow() - observed > pd.Timedelta(hours=3):
        return pd.DataFrame()  # stale station report
    row = {
        "temperature": main.get("temp"),
        "humidity": main.get("humidity"),
        "pressure": main.get("sea_level", main.get("pressure")),
        "wind_speed": wind.get("speed"),
        "wind_dir": wind.get("deg"),
        "cloud_cover": payload.get("clouds", {}).get("all"),
        # OpenWeather omits the rain block entirely when it is not raining.
        "precipitation": payload.get("rain", {}).get("1h", 0.0),
    }
    return pd.DataFrame([row], index=pd.DatetimeIndex([observed.floor("h")])).astype("float64")


def parse_pollution(payload: dict) -> pd.DataFrame:
    rows, index = [], []
    for item in payload.get("list", []):
        c = item.get("components", {})
        row = {
            "pm2_5": c.get("pm2_5", math.nan),
            "pm10": c.get("pm10", math.nan),
            "no2": c.get("no2", math.nan),
            "o3": c.get("o3", math.nan),
            "so2": c.get("so2", math.nan),
            "co": c.get("co", math.nan),
        }
        row["aqi"] = us_aqi(row["pm2_5"], row["pm10"])
        rows.append(row)
        index.append(pd.to_datetime(item["dt"], unit="s", utc=True).floor("h"))
    if not rows:
        return pd.DataFrame()
    frame = pd.DataFrame(rows, index=pd.DatetimeIndex(index)).astype("float64")
    return frame[~frame.index.duplicated(keep="last")].sort_index()


def fetch_current_weather() -> pd.DataFrame:
    return parse_current(get_json(WEATHER_URL, _params(units="metric")))


def fetch_pollution(start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    params = _params(start=int(start.timestamp()), end=int(min(end, utcnow()).timestamp()))
    return parse_pollution(get_json(POLLUTION_URL, params))
