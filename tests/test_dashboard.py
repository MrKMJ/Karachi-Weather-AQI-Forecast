"""Render every dashboard tab headlessly against a populated local store."""

from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from weathercast import config
from weathercast.agents.graph import run_agents
from weathercast.ingest import load_features
from weathercast.models.classical import RidgeForecaster
from weathercast.train import run_training

APP = str(Path(__file__).resolve().parent.parent / "dashboard" / "app.py")


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    import streamlit as st

    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(config, "STORE_BACKEND", "local")
    st.cache_data.clear()
    st.cache_resource.clear()


def render() -> AppTest:
    app = AppTest.from_file(APP, default_timeout=120).run()
    assert not app.exception, [e.value for e in app.exception]
    assert not app.error, [e.value for e in app.error]  # panels report failures with st.error
    return app


def test_empty_store_explains_what_to_do():
    app = render()
    assert any("No forecast yet" in i.value for i in app.info)


def test_every_panel_renders_with_data(store):
    run_training(store, families=[RidgeForecaster()], validation_days=20, with_shap=True)
    now = load_features(store).index.max() + pd.Timedelta(minutes=10)
    run_agents(store, now=now)
    app = render()
    headings = [s.value for s in app.subheader]
    for expected in ("Next 24 hours", "Alerts in the current forecast", "Agent decisions",
                     "LLM calls", "Latest drift check", "Drift events", "Failed LLM calls",
                     "Champions"):
        assert expected in headings
    assert len(app.metric) >= 6
    for key in ("model_metric", "eda_metric", "shap_metric"):
        box = app.selectbox(key=key)
        for option in ("temperature", "wind_speed"):
            box.set_value(option).run()
            assert not app.exception and not app.error, [e.value for e in app.error]
            box = app.selectbox(key=key)
