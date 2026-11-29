"""Models, champion replacement and the agent graph, end to end on synthetic data."""

import json
import warnings

import numpy as np
import pandas as pd
import pytest

from weathercast import config
from weathercast.agents.alert import classify
from weathercast.agents.context import load_memory
from weathercast.agents.graph import run_agents
from weathercast.agents.llm import LLMClient
from weathercast.agents.rules import evaluate, heat_index_c
from weathercast.ingest import load_features
from weathercast.models.classical import RidgeForecaster
from weathercast.models.common import Forecaster, naive_forecast
from weathercast.models.statistical import BURN_IN_HOURS, SarimaxForecaster
from weathercast.registry import load_bundle
from weathercast.train import run_training, split


def test_split_leaves_a_24h_gap(store):
    frame = load_features(store)
    train, val = split(frame, 20)
    assert val.min() - train.max() >= pd.Timedelta(hours=config.HORIZON)
    assert frame.loc[val, "target_temperature"].notna().all()


def test_naive_baseline_is_the_value_24h_before_the_target(store):
    frame = load_features(store)
    origin = frame.index[300:301]
    assert naive_forecast(frame, origin, "temperature")[0] == frame.loc[origin[0], "temperature"]


def test_sarimax_fast_forecast_matches_statsmodels(store):
    frame = load_features(store)
    model = SarimaxForecaster(fit_hours=24 * 30)
    model.fit(frame, frame.index[:-500], ["temperature"])
    origin = frame.index[-200]
    fast = model.predict(frame, pd.DatetimeIndex([origin]), "temperature")[0]

    change, x = model._design(frame, "temperature",
                              origin - pd.Timedelta(hours=BURN_IN_HOURS), origin)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = model._model(change.to_numpy(), x.loc[change.index].to_numpy()).filter(
            model.params["temperature"])
        step = result.forecast(24, exog=x.iloc[len(change):].to_numpy())[-1]
    slow = frame.loc[origin, "temperature"] + step * model.scales["temperature"]
    assert fast == pytest.approx(slow, abs=1e-6)


def test_sarimax_forecast_ignores_the_future(store):
    frame = load_features(store)
    model = SarimaxForecaster(fit_hours=24 * 30)
    model.fit(frame, frame.index[:-500], ["temperature"])
    origins = frame.index[-200:-190]
    changed = frame.copy()
    changed.loc[changed.index > origins.max(), "temperature"] += 100
    np.testing.assert_allclose(model.predict(changed, origins, "temperature"),
                               model.predict(frame, origins, "temperature"))


class Constant(Forecaster):
    """Predicts truth plus a fixed error, which makes the winner predictable."""

    def __init__(self, family, error):
        self.family, self.error = family, error

    def fit(self, frame, train_origins, targets):
        pass

    def predict(self, frame, origins, target):
        return frame.loc[origins, f"target_{target}"].fillna(0).to_numpy() + self.error


def test_champion_is_replaced_only_by_a_better_model(store):
    first = run_training(store, families=[Constant("ridge", 1.0)], validation_days=20, with_shap=False)
    assert first["model_version"] == 1 and set(first["replaced"]) == set(config.TARGETS)

    worse = run_training(store, families=[Constant("lstm", 2.0)], validation_days=20, with_shap=False)
    assert worse["model_version"] == 1 and worse["replaced"] == []
    assert load_bundle(store)[0]["champions"]["aqi"]["family"] == "ridge"

    better = run_training(store, families=[Constant("sarimax", 0.1)], validation_days=20,
                          with_shap=False)
    assert better["model_version"] == 2
    assert load_bundle(store)[0]["champions"]["aqi"]["family"] == "sarimax"


def test_alert_rules_cover_hazards():
    index = pd.date_range("2026-06-01", periods=24, freq="h", tz="UTC")
    calm = pd.DataFrame({"aqi": 40.0, "temperature": 25.0, "precipitation": 0.0,
                         "rain_probability": 0.0, "humidity": 50.0, "uv_index": 1.0,
                         "wind_speed": 2.0}, index=index)
    assert evaluate(calm) == []
    storm = calm.assign(aqi=320.0, temperature=43.0, precipitation=9.0, rain_probability=90.0,
                        humidity=85.0, uv_index=11.5, wind_speed=18.0)
    found = {a["hazard"]: a for a in evaluate(storm)}
    assert {"air_pollution", "heat", "rain_likely", "heavy_rain", "daily_rain", "humid_heat",
            "uv", "wind"} <= set(found)
    assert found["air_pollution"]["severity"] == 4
    assert all(a["msg_public"] and a["msg_sensitive"] and a["msg_outdoor"] for a in found.values())


def test_heat_index_matches_nws_table():
    assert heat_index_c(32.2, 70) == pytest.approx(40.6, abs=0.6)  # 90 °F, 70% -> 105 °F


def test_alert_episodes_are_not_repeated():
    now = pd.Timestamp("2026-06-01", tz="UTC")
    alert = {"hazard": "uv", "severity": 2}
    memory = {"uv": {"severity": 2, "last_seen": now.isoformat()}}
    status = lambda a, m, t: classify([a], m, t)[0][0]["status"]  # noqa: E731
    assert status(alert, {}, now) == "new"
    assert status(alert, memory, now + pd.Timedelta(hours=1)) == "continuing"
    assert status(alert | {"severity": 3}, memory, now) == "escalated"
    assert status(alert, memory, now + pd.Timedelta(hours=12)) == "new"


def test_agent_graph_end_to_end(store):
    run_training(store, families=[RidgeForecaster()], validation_days=20, with_shap=False)
    now = load_features(store).index.max() + pd.Timedelta(minutes=10)

    first = run_agents(store, now=now)
    assert first["failed_agents"] == [] and first["forecast_hours"] == 24
    assert first["report"]
    ledger = store.read("forecast_ledger")
    assert set(ledger["metric"]) == set(config.TARGETS) | {"wind_direction"}
    assert (ledger["target_time"] > ledger["origin_time"]).all()
    assert (ledger["target_time"] > load_features(store).index.max()).all()
    for name in ("agent_decisions", "llm_calls", "weather_reports", "ledger_state"):
        assert len(store.read(name)), name

    second = run_agents(store, now=now + pd.Timedelta(minutes=30))
    assert second["failed_agents"] == []
    assert second["report"] is None  # same day and no new alert
    assert len(store.read("weather_reports")) == 1
    assert load_memory(store)["drift_metrics"]


def test_drift_triggers_training_once_per_cooldown(store):
    run_training(store, families=[RidgeForecaster()], validation_days=20, with_shap=False)
    raw = store.read("raw_observations")
    recent = raw["event_time"] > raw["event_time"].max() - pd.Timedelta(days=7)
    shifted = raw[recent].assign(openmeteo_temperature=lambda f: f["openmeteo_temperature"] + 15)
    store.upsert("raw_observations", shifted)
    store.flush()
    now = raw["event_time"].max() + pd.Timedelta(minutes=10)

    first = run_agents(store, now=now)
    assert first["drift_events"] >= 1 and "drift" in first["pending_training"]
    events = store.read("drift_log")
    assert "temperature" in set(events["metric"])
    assert (events["score"] > events["threshold"]).all()
    team = json.loads(store.read("agent_decisions").query("agent == 'drift'").iloc[0]["details"])
    assert "temperature" in team["events"]

    again = run_agents(store, now=now + pd.Timedelta(hours=1))
    assert again["drift_events"] == 0


def test_agents_report_missing_model_instead_of_crashing(store):
    result = run_agents(store)
    assert result["forecast_hours"] == 0
    assert "No registered model" in " ".join(store.read("failure_log")["error"])


def test_clip_keeps_physical_ranges(store):
    frame = load_features(store)
    model = RidgeForecaster()
    model.fit(frame, frame.index[100:-1000], ["humidity", "rain"])
    for target, low, high in (("humidity", 0, 100), ("rain", 0, 1)):
        values = model.predict(frame, frame.index[-500:], target)
        assert np.all((values >= low) & (values <= high))


class _Reply:
    status_code, text, headers = 200, "", {}

    def __init__(self, content):
        self.content = content

    def raise_for_status(self):
        pass

    def json(self):
        return {"choices": [{"message": {"content": self.content}}]}


class _InventingModel:
    """A language model that always makes up a temperature (or returns nothing)."""

    def __init__(self, content):
        self.content = content

    def post(self, *args, **kwargs):
        return _Reply(self.content)


@pytest.mark.parametrize("content", [
    json.dumps({"headline": "Record heat grips the city",
                "body": " ".join(["Temperatures will reach 77 degrees."] * 20)}),
    "",
], ids=["invented-number", "empty"])
def test_unusable_llm_output_falls_back_to_templates(store, content):
    run_training(store, families=[RidgeForecaster()], validation_days=20, with_shap=False)
    llm = LLMClient("r", api_key="k", models=["m"], session=_InventingModel(content),
                    sleep=lambda s: None)
    now = load_features(store).index.max() + pd.Timedelta(minutes=10)
    assert run_agents(store, llm=llm, now=now)["failed_agents"] == []
    assert set(store.read("weather_reports")["source"]) == {"template"}
    calls = store.read("llm_calls")
    assert set(calls["status"]) == {"invalid_output"}
    assert store.read("failure_log")["component"].str.startswith("llm.").any()
