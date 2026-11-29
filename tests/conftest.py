"""Synthetic data so the tests never touch the network or real credentials."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from weathercast import config
from weathercast.features import build_features
from weathercast.fusion import combine_sources
from weathercast.ingest import to_table
from weathercast.store.local import LocalStore


def synthetic_source(hours: int = 24 * 200, seed: int = 0, end: str = "2026-06-30 23:00") -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    index = pd.date_range(end=pd.Timestamp(end, tz="UTC"), periods=hours, freq="h")
    day = np.sin(2 * np.pi * (index.hour - 4) / 24)
    noise = lambda scale: rng.normal(0, scale, hours)  # noqa: E731
    return pd.DataFrame(
        {
            "temperature": 27 + 5 * day + noise(0.6),
            "humidity": np.clip(65 - 20 * day + noise(3), 5, 100),
            "precipitation": np.where(rng.random(hours) < 0.04, rng.gamma(2, 1.0, hours), 0.0),
            "wind_speed": np.clip(3 + day + noise(0.5), 0, None),
            "wind_dir": np.mod(250 + noise(20), 360),
            "pressure": 1008 + noise(1.5),
            "cloud_cover": np.clip(30 + noise(20), 0, 100),
            "dew_point": 19 + noise(1),
            "aqi": np.clip(95 - 20 * day + noise(6), 0, 500),
            "pm2_5": np.clip(35 + noise(5), 0, None),
            "pm10": np.clip(70 + noise(8), 0, None),
            "no2": np.clip(15 + noise(3), 0, None),
            "o3": np.clip(60 + noise(8), 0, None),
            "so2": np.clip(8 + noise(2), 0, None),
            "co": np.clip(300 + noise(30), 0, None),
            "uv_index": np.clip(9 * day, 0, None),
        },
        index=index,
    )


@pytest.fixture(autouse=True)
def no_credentials(monkeypatch):
    for name in ("OPENWEATHER_API_KEY", "AQICN_TOKEN", "GROQ_API_KEY", "TEAM_WEBHOOK_URL",
                 "GITHUB_TOKEN", "GITHUB_REPOSITORY", "HOPSWORKS_API_KEY"):
        monkeypatch.setattr(config, name, "")


@pytest.fixture
def raw() -> pd.DataFrame:
    return combine_sources({"openmeteo": synthetic_source()})


@pytest.fixture
def store(tmp_path, raw) -> LocalStore:
    store = LocalStore(tmp_path)
    store.upsert("raw_observations", to_table(raw))
    store.upsert("hourly_features", to_table(build_features(raw)))
    store.flush()
    return store
