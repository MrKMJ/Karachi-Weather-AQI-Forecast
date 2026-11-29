"""AQICN (World Air Quality Index) live station feed for the nearest station."""

from __future__ import annotations

import math

import pandas as pd

from .. import config
from ..utils import SourceError, get_json, utcnow

FEED_URL = "https://api.waqi.info/feed/geo:{lat};{lon}/"
MAX_AGE_HOURS = 3
MAX_DISTANCE_KM = 100


def enabled() -> bool:
    return bool(config.AQICN_TOKEN)


def _distance_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = (math.sin((p2 - p1) / 2) ** 2
         + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2)
    return 2 * 6371 * math.asin(math.sqrt(a))


def parse_feed(payload: dict) -> pd.DataFrame:
    """Return one row, or raise SourceError explaining why the reading is unusable."""
    if payload.get("status") != "ok":
        raise SourceError(f"AQICN status {payload.get('status')}: {payload.get('data')}")
    data = payload["data"]
    try:
        aqi = float(data["aqi"])
    except (KeyError, TypeError, ValueError):
        raise SourceError(f"AQICN station reports no AQI value ({data.get('aqi')!r})") from None
    stamp = data.get("time", {}).get("iso")
    if not stamp:
        raise SourceError("AQICN reading has no timestamp")
    observed = pd.Timestamp(stamp).tz_convert("UTC")
    age = utcnow() - observed
    if age > pd.Timedelta(hours=MAX_AGE_HOURS):
        raise SourceError(f"AQICN reading is stale (observed {observed:%Y-%m-%d %H:%M} UTC)")
    geo = data.get("city", {}).get("geo")
    if geo and len(geo) == 2:
        km = _distance_km(config.LATITUDE, config.LONGITUDE, float(geo[0]), float(geo[1]))
        if km > MAX_DISTANCE_KM:
            raise SourceError(f"Nearest AQICN station is {km:.0f} km away")
    return pd.DataFrame([{"aqi": aqi}], index=pd.DatetimeIndex([observed.floor("h")]))


def fetch_current() -> pd.DataFrame:
    url = FEED_URL.format(lat=config.LATITUDE, lon=config.LONGITUDE)
    return parse_feed(get_json(url, {"token": config.AQICN_TOKEN}))
