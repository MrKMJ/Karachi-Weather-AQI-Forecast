"""Central configuration. Everything is overridable through environment variables."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")


def env(name: str, default: str = "") -> str:
    # GitHub Actions passes unset secrets as empty strings, so treat "" as unset.
    return os.environ.get(name, "").strip() or default


# --- City -------------------------------------------------------------------
CITY = env("CITY_NAME", "Karachi")
LATITUDE = float(env("CITY_LAT", "24.8607"))
LONGITUDE = float(env("CITY_LON", "67.0011"))
TIMEZONE = env("CITY_TZ", "Asia/Karachi")

# --- Credentials (all optional; each feature degrades gracefully) -----------
OPENWEATHER_API_KEY = env("OPENWEATHER_API_KEY")
AQICN_TOKEN = env("AQICN_TOKEN")
HOPSWORKS_API_KEY = env("HOPSWORKS_API_KEY")
HOPSWORKS_PROJECT = env("HOPSWORKS_PROJECT")
HOPSWORKS_HOST = env("HOPSWORKS_HOST")
GROQ_API_KEY = env("GROQ_API_KEY")
LLM_BASE_URL = env("LLM_BASE_URL", "https://api.groq.com/openai/v1")
LLM_MODELS = [
    m.strip()
    for m in env("LLM_MODELS", "openai/gpt-oss-120b,openai/gpt-oss-20b").split(",")
    if m.strip()
]
LLM_TIMEOUT_S = float(env("LLM_TIMEOUT_S", "40"))
TEAM_WEBHOOK_URL = env("TEAM_WEBHOOK_URL")
GITHUB_TOKEN = env("GITHUB_TOKEN")
GITHUB_REPOSITORY = env("GITHUB_REPOSITORY")
GITHUB_REF_NAME = env("GITHUB_REF_NAME", "main")

# --- Storage ----------------------------------------------------------------
# "auto" picks Hopsworks when an API key is present, otherwise local parquet.
STORE_BACKEND = env("STORE_BACKEND", "auto").lower()
DATA_DIR = Path(env("DATA_DIR", str(ROOT / "data")))
MODEL_NAME = env("MODEL_NAME", f"{CITY.lower()}_forecast_champions")

# --- Modelling --------------------------------------------------------------
HORIZON = 24
BACKFILL_DAYS = int(env("BACKFILL_DAYS", "730"))
VALIDATION_DAYS = int(env("VALIDATION_DAYS", "60"))
INGEST_LOOKBACK_HOURS = int(env("INGEST_LOOKBACK_HOURS", "72"))

# Quantities the models learn. wind_u / wind_v exist so that direction can be
# forecast without the 359-to-0 degree discontinuity.
TARGETS = [
    "aqi",
    "temperature",
    "precipitation",
    "rain",
    "humidity",
    "uv_index",
    "wind_speed",
    "wind_u",
    "wind_v",
]
# For these the learners predict the change from the current value, so that a
# model which learns nothing collapses to the persistence baseline.
DELTA_TARGETS = {"aqi", "temperature", "humidity", "uv_index", "wind_speed", "wind_u", "wind_v"}
CLIP_RANGES = {
    "aqi": (0.0, 500.0),
    "temperature": (-30.0, 60.0),
    "precipitation": (0.0, None),
    "rain": (0.0, 1.0),
    "humidity": (0.0, 100.0),
    "uv_index": (0.0, 16.0),
    "wind_speed": (0.0, None),
    "wind_u": (None, None),
    "wind_v": (None, None),
}
UNITS = {
    "aqi": "US AQI",
    "temperature": "°C",
    "precipitation": "mm",
    "rain": "probability",
    "humidity": "%",
    "uv_index": "index",
    "wind_speed": "m/s",
    "wind_u": "m/s",
    "wind_v": "m/s",
    "wind_direction": "degrees",
}
RAIN_THRESHOLD_MM = 0.1

# --- Drift ------------------------------------------------------------------
DRIFT_VARIABLES = [
    "aqi",
    "pm2_5",
    "temperature",
    "humidity",
    "precipitation",
    "uv_index",
    "wind_speed",
    "pressure",
]
DATA_DRIFT_WINDOW_H = 168
DATA_DRIFT_MIN_THRESHOLD = 0.5
MODEL_DRIFT_WINDOW_H = 72
MODEL_DRIFT_MIN_SAMPLES = 24
MODEL_DRIFT_RATIO = float(env("MODEL_DRIFT_RATIO", "1.5"))
# Floors stop a near-zero validation error (e.g. a dry season for rain) from
# turning any small miss into "drift".
MODEL_DRIFT_RMSE_FLOOR = {
    "aqi": 8.0,
    "temperature": 0.8,
    "precipitation": 0.3,
    "rain": 0.2,
    "humidity": 4.0,
    "uv_index": 0.5,
    "wind_speed": 0.6,
    "wind_u": 0.7,
    "wind_v": 0.7,
}
TRAIN_COOLDOWN_H = int(env("TRAIN_COOLDOWN_H", "24"))
