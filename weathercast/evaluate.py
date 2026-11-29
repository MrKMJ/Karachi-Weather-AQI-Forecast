"""Back-test the agents for the project report (writes ``docs/AGENT_EVALUATION.md``).

Nothing here writes to the Forecast Ledger: forecasts are regenerated in memory
for the validation window of the registered model.

* Alert quality: hazards raised from each day's forecast versus hazards the same
  fixed rules find in what was then observed.
* Drift detection: how often each detector fires on real data, and whether it
  catches shifts injected on purpose.
* LLM reliability: summary of the logged calls.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config
from .agents.context import Context
from .agents.drift import data_drift, model_drift
from .agents.rules import evaluate
from .features import feature_columns, observed_values
from .fusion import wind_direction
from .ingest import load_features
from .registry import load_bundle, predict_champion
from .store import Store
from .utils import utcnow

ALERT_COLUMNS = ["aqi", "temperature", "precipitation", "humidity", "uv_index", "wind_speed"]
INJECTED_SHIFTS = (0.5, 1.0, 2.0)  # in training standard deviations


def _predictions(bundle, frame, origins) -> pd.DataFrame:
    target_times = origins + pd.Timedelta(hours=config.HORIZON)
    data = {t: predict_champion(bundle, frame, origins, t) for t in config.TARGETS}
    return pd.DataFrame(data, index=target_times)


def _as_alert_input(values: pd.DataFrame, probability: str) -> pd.DataFrame:
    out = values[ALERT_COLUMNS].copy()
    out["rain_probability"] = values[probability] * 100
    return out


def alert_quality(predicted: pd.DataFrame, naive: pd.DataFrame, observed: pd.DataFrame) -> tuple:
    """Compare hazard sets day by day. Each day is one 24-hour forecast window."""
    counts: dict[str, dict] = {}
    days = predicted.index.tz_convert(config.TIMEZONE).normalize()
    used = 0
    for day in days.unique():
        index = predicted.index[days == day]
        truth = observed.reindex(index)
        if len(index) < 24 or truth[ALERT_COLUMNS].isna().any().any():
            continue
        used += 1
        actual = {a["hazard"]: a["severity"] for a in evaluate(_as_alert_input(truth, "rain"))}
        for source, frame in (("model", predicted), ("naive", naive)):
            raised = {a["hazard"]: a["severity"]
                      for a in evaluate(_as_alert_input(frame.reindex(index), "rain"))}
            for hazard in set(actual) | set(raised):
                c = counts.setdefault(hazard, {
                    s: {"tp": 0, "fp": 0, "fn": 0, "same_severity": 0} for s in ("model", "naive")})
                if hazard in raised and hazard in actual:
                    c[source]["tp"] += 1
                    c[source]["same_severity"] += raised[hazard] == actual[hazard]
                elif hazard in raised:
                    c[source]["fp"] += 1
                else:
                    c[source]["fn"] += 1
    return counts, used


def _ratio(a: int, b: int) -> str:
    return f"{a / b:.0%}" if b else "n/a"


def drift_backtest(bundle, observed: pd.DataFrame, predicted: pd.DataFrame,
                   days: pd.DatetimeIndex) -> tuple:
    ledger = pd.concat([
        pd.DataFrame({"metric": t, "target_time": predicted.index, "forecast": predicted[t],
                      "event_time": predicted.index - pd.Timedelta(hours=config.HORIZON)})
        for t in config.TARGETS], ignore_index=True)
    fired: dict[tuple, int] = {}
    checked: dict[tuple, int] = {}
    for day in days:
        history = observed.loc[:day]
        for result in data_drift(bundle, history) + model_drift(bundle, ledger, history):
            key = (result["drift_type"], result["metric"])
            checked[key] = checked.get(key, 0) + 1
            fired[key] = fired.get(key, 0) + int(result["drifted"])
    return fired, checked


def injection_test(bundle, observed: pd.DataFrame, days: pd.DatetimeIndex) -> dict:
    """Add a constant offset to the last week of one variable and see if it is flagged."""
    reference = bundle["drift_reference"]
    spread = reference.std()
    outcome = {}
    for size in INJECTED_SHIFTS:
        for variable in reference.columns:
            hits = total = 0
            for day in days[::7]:
                history = observed.loc[:day].copy()
                start = day - pd.Timedelta(hours=config.DATA_DRIFT_WINDOW_H - 1)
                history.loc[start:, variable] += size * spread[variable]
                result = {r["metric"]: r["drifted"] for r in data_drift(bundle, history)}
                if variable in result:
                    total += 1
                    hits += int(result[variable])
            outcome[(variable, size)] = (hits, total)
    return outcome


def llm_summary(store: Store) -> list[str]:
    calls = store.read("llm_calls")
    if calls.empty:
        return ["No LLM calls have been logged yet."]
    made = calls[calls["status"] != "skipped_no_key"]
    lines = []
    if made.empty:
        lines.append(f"All {len(calls)} logged entries are `skipped_no_key`: no `GROQ_API_KEY` was "
                     "configured, so **no LLM request has been made** and every alert and report "
                     "used the deterministic template.")
        return lines
    lines += [f"{len(made)} requests, {(made['status'] == 'ok').mean():.1%} successful.", "",
              "| agent | model | status | calls | median latency (ms) |", "|---|---|---|---|---|"]
    grouped = made.groupby(["agent", "model", "status"])["latency_ms"].agg(["count", "median"])
    for (agent, model, status), row in grouped.iterrows():
        lines.append(f"| {agent} | {model} | {status} | {int(row['count'])} | {row['median']:.0f} |")
    failed = made[made["status"] != "ok"]
    if len(failed):
        lines += ["", "Most recent failure messages:", ""]
        for _, row in failed.sort_values("event_time").tail(5).iterrows():
            lines.append(f"- `{row['status']}` ({row['model']}): {row['error'][:200]}")
    return lines


def evaluate_agents(store: Store) -> dict:
    bundle, version = load_bundle(store)
    if bundle is None:
        raise RuntimeError("No registered model. Run `python -m weathercast train` first.")
    ctx = Context(store=store, run_id="evaluation", llm=None)
    frame = load_features(store)
    observed = observed_values(ctx.raw())
    observed = observed.reindex(pd.date_range(observed.index.min(), observed.index.max(), freq="h"))

    # Only hours after the model's training data are a fair test.
    start = bundle["train_end"] + pd.Timedelta(hours=config.HORIZON)
    complete = frame.index[frame[feature_columns()].notna().all(axis=1)]
    origins = complete[(complete > start) &
                       (complete <= observed.index.max() - pd.Timedelta(hours=config.HORIZON))]
    predicted = _predictions(bundle, frame, origins)
    naive = frame.loc[origins, config.TARGETS].set_axis(predicted.index)

    counts, used = alert_quality(predicted, naive, observed)
    days = pd.date_range(predicted.index.min() + pd.Timedelta(hours=config.MODEL_DRIFT_WINDOW_H),
                         predicted.index.max(), freq="24h")
    fired, checked = drift_backtest(bundle, observed, predicted, days)
    injected = injection_test(bundle, observed, days)
    windy = observed["wind_speed"].reindex(predicted.index) >= 1
    truth_direction = wind_direction(observed["wind_u"].reindex(predicted.index),
                                     observed["wind_v"].reindex(predicted.index))
    error = np.abs((wind_direction(predicted["wind_u"], predicted["wind_v"]) - truth_direction
                    + 180) % 360 - 180)

    local_start = predicted.index.min().tz_convert(config.TIMEZONE)
    local_end = predicted.index.max().tz_convert(config.TIMEZONE)
    lines = [
        "# Agent evaluation (back-test)", "",
        f"Model version v{version}; forecasts regenerated for {local_start:%d %b %Y} to "
        f"{local_end:%d %b %Y}. Generated {utcnow():%d %b %Y %H:%M} UTC by "
        "`python -m weathercast evaluate-agents`.", "",
        "> The champions were *selected* on this same window, so accuracy figures are somewhat "
        "optimistic compared with live operation.", "",
        "## Alert quality", "",
        f"{used} complete forecast days. A hazard counts once per day. \"Observed\" means the same "
        "fixed rules applied to what actually happened. Naive = alerts raised from the previous "
        "day's values.", "",
        "| hazard | observed days | model precision | model recall | exact severity | naive precision | naive recall |",
        "|---|---|---|---|---|---|---|",
    ]
    totals = {s: {"tp": 0, "fp": 0, "fn": 0} for s in ("model", "naive")}
    for hazard, c in sorted(counts.items()):
        m, n = c["model"], c["naive"]
        for source, values in (("model", m), ("naive", n)):
            for key in totals[source]:
                totals[source][key] += values[key]
        lines.append(
            f"| {hazard} | {m['tp'] + m['fn']} | {_ratio(m['tp'], m['tp'] + m['fp'])} | "
            f"{_ratio(m['tp'], m['tp'] + m['fn'])} | {_ratio(m['same_severity'], m['tp'])} | "
            f"{_ratio(n['tp'], n['tp'] + n['fp'])} | {_ratio(n['tp'], n['tp'] + n['fn'])} |")
    m, n = totals["model"], totals["naive"]
    lines.append(
        f"| **all** | {m['tp'] + m['fn']} | {_ratio(m['tp'], m['tp'] + m['fp'])} | "
        f"{_ratio(m['tp'], m['tp'] + m['fn'])} | | {_ratio(n['tp'], n['tp'] + n['fp'])} | "
        f"{_ratio(n['tp'], n['tp'] + n['fn'])} |")
    absent = sorted({"air_pollution", "heat", "cold", "rain_likely", "heavy_rain", "daily_rain",
                     "humid_heat", "dry_air", "uv", "wind"} - set(counts))
    if absent:
        lines += ["", "Hazards neither forecast nor observed in this window (quality unmeasured): "
                  + ", ".join(absent) + "."]

    lines += ["", "## Drift detection on real data", "",
              f"One check per day for {len(days)} days (the live agent checks hourly but logs a "
              "persisting event once per cool-down).", "",
              "| type | metric | days flagged | days checked |", "|---|---|---|---|"]
    for key in sorted(checked):
        lines.append(f"| {key[0]} | {key[1]} | {fired[key]} | {checked[key]} |")

    lines += ["", "## Drift detection on injected shifts", "",
              "A constant offset (in training standard deviations) added to the last 7 days of one "
              "variable; share of weekly test windows in which that variable was flagged.", "",
              "| variable | " + " | ".join(f"+{s} std" for s in INJECTED_SHIFTS) + " | threshold |",
              "|---|" + "---|" * (len(INJECTED_SHIFTS) + 1)]
    for variable in bundle["drift_reference"].columns:
        cells = [_ratio(*injected[(variable, s)]) for s in INJECTED_SHIFTS]
        lines.append(f"| {variable} | " + " | ".join(cells)
                     + f" | {bundle['drift_thresholds'][variable]:.2f} |")

    lines += ["", "## Wind direction", "",
              f"Mean circular error of the champion forecast for hours with wind ≥ 1 m/s: "
              f"{np.nanmean(error[windy.to_numpy()]):.1f}°.", "",
              "## LLM calls", ""] + llm_summary(store) + [""]
    (config.ROOT / "docs").mkdir(exist_ok=True)
    (config.ROOT / "docs" / "AGENT_EVALUATION.md").write_text("\n".join(lines), encoding="utf-8")
    return {"report": "docs/AGENT_EVALUATION.md", "alert_days": used, "drift_days": len(days),
            "totals": totals}
