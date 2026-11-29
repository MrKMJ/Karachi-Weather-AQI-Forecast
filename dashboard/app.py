"""Streamlit dashboard. Run with ``streamlit run dashboard/app.py``."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

st.set_page_config(page_title="City weather and air-quality forecast", layout="wide")

# Streamlit Cloud secrets become environment variables before the config is read.
try:
    for _key, _value in st.secrets.items():
        if isinstance(_value, str):
            os.environ.setdefault(_key, _value)
except Exception:  # noqa: BLE001 - no secrets file is fine for local use
    pass

import charts  # noqa: E402
from weathercast import config  # noqa: E402
from weathercast.features import observed_values  # noqa: E402
from weathercast.ingest import from_table  # noqa: E402
from weathercast.store import get_store  # noqa: E402

METRIC_LABELS = {
    "aqi": "Air quality index", "temperature": "Temperature", "precipitation": "Precipitation",
    "rain": "Rain probability", "humidity": "Humidity", "uv_index": "UV index",
    "wind_speed": "Wind speed", "wind_u": "Wind (east-west)", "wind_v": "Wind (north-south)",
}
SEVERITY_BADGE = {1: "🟡 Advisory", 2: "🟠 Warning", 3: "🔴 Severe", 4: "🟣 Extreme"}


@st.cache_resource(show_spinner="Connecting to the feature store…")
def store():
    return get_store()


@st.cache_data(ttl=600, show_spinner="Loading data…")
def table(name: str) -> pd.DataFrame:
    return store().read(name, fresh=True)


def palette() -> dict:
    theme = getattr(getattr(st, "context", None), "theme", None)
    return charts.PALETTES["dark" if getattr(theme, "type", None) == "dark" else "light"]


def local(frame_or_series):
    """Show timestamps in the city's time zone."""
    out = frame_or_series.copy()
    out.index = out.index.tz_convert(config.TIMEZONE).tz_localize(None)
    return out


def local_columns(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    for column in out.columns:
        if isinstance(out[column].dtype, pd.DatetimeTZDtype):
            out[column] = out[column].dt.tz_convert(config.TIMEZONE).dt.strftime("%d %b %H:%M")
    return out


def show_table(frame: pd.DataFrame, columns: list, empty: str, newest: int = 200) -> None:
    if frame.empty:
        st.info(empty)
        return
    view = frame.sort_values("event_time", ascending=False).head(newest)[columns]
    st.dataframe(local_columns(view), width="stretch", hide_index=True)


def plot(figure) -> None:
    st.plotly_chart(figure, width="stretch", config={"displayModeBar": False})


def memory() -> dict:
    rows = table("ledger_state")
    rows = rows[rows["id"] == "agent_state"]
    return json.loads(rows.iloc[-1]["state_json"]) if len(rows) else {}


@st.cache_data(ttl=600)
def observations() -> pd.DataFrame:
    rows = table("raw_observations")
    return observed_values(from_table(rows)) if len(rows) else pd.DataFrame()


# -- tabs -----------------------------------------------------------------------------
def forecast_tab(p: dict) -> None:
    reports, ledger, observed = table("weather_reports"), table("forecast_ledger"), observations()
    if ledger.empty or observed.empty:
        st.info("No forecast yet. The hourly pipeline publishes one after the first training run.")
        return
    newest = ledger.loc[ledger["event_time"] == ledger["event_time"].max()]
    wide = newest.pivot_table(index="target_time", columns="metric", values="forecast")
    issued = newest["event_time"].iloc[0]
    age = (pd.Timestamp.now(tz="UTC") - issued).total_seconds() / 3600
    st.caption(f"Forecast issued {issued.tz_convert(config.TIMEZONE):%A %d %B, %H:%M} local time "
               f"({age:.1f} hours ago), model {newest['model_version'].iloc[0]}.")
    if age > 3:
        st.warning("This forecast is more than 3 hours old. Check the hourly pipeline.")

    if len(reports):
        report = reports.sort_values("event_time").iloc[-1]
        with st.container(border=True):
            st.subheader(report["headline"])
            st.write(report["body"])
            writer = "the rule-based template" if report["source"] == "template" else report["source"]
            st.caption(f"Written by {writer} · trigger: {report['reason']}")

    st.subheader("Next 24 hours")
    tiles = st.columns(6)
    tiles[0].metric("AQI (peak)", f"{wide['aqi'].max():.0f}")
    tiles[1].metric("Temperature", f"{wide['temperature'].min():.0f}–{wide['temperature'].max():.0f} °C")
    tiles[2].metric("Rain chance (peak)", f"{wide['rain'].max() * 100:.0f}%",
                    help=f"Forecast total: {wide['precipitation'].sum():.1f} mm")
    tiles[3].metric("Humidity", f"{wide['humidity'].min():.0f}–{wide['humidity'].max():.0f}%")
    tiles[4].metric("UV index (peak)", f"{wide['uv_index'].max():.1f}")
    tiles[5].metric("Wind (peak)", f"{wide['wind_speed'].max():.1f} m/s")

    recent = observed.loc[observed.index > observed.index.max() - pd.Timedelta(hours=48)]
    panels = [("aqi", "US AQI"), ("temperature", "°C"), ("humidity", "%"),
              ("uv_index", "index"), ("wind_speed", "m/s"), ("precipitation", "mm per hour")]
    columns = st.columns(2)
    for i, (metric, unit) in enumerate(panels):
        with columns[i % 2]:
            figure = charts.forecast_line(local(recent[metric]), local(wide[metric]), p,
                                          METRIC_LABELS[metric], unit)
            if metric == "precipitation":  # keep trace amounts from looking like a storm
                top = max(1.0, float(max(recent[metric].max(), wide[metric].max())) * 1.2)
                figure.update_yaxes(range=[0, top])
            plot(figure)
    columns = st.columns(2)
    with columns[0]:
        probability = local(wide["rain"] * 100)
        figure = charts.bars(probability.index, probability, p, "Rain probability forecast", "%",
                             colour=p["orange"], hover="%{x|%a %H:%M}<br>%{y:.0f}%<extra></extra>")
        figure.update_yaxes(range=[0, 100])
        plot(figure)
    with columns[1]:
        plot(charts.wind_direction(local(wide["wind_direction"]), p))
    with st.expander("Forecast table"):
        view = local(wide)
        view["rain"] = view["rain"] * 100
        st.dataframe(view.rename(columns={"rain": "rain_probability_%"}).round(2), width="stretch")


def activity_tab() -> None:
    state, alerts = memory(), table("alerts")
    st.subheader("Alerts in the current forecast")
    current = state.get("current_alerts", [])
    if not current:
        st.success("No hazards are forecast for the next 24 hours.")
    for alert in current:
        with st.container(border=True):
            window = [pd.Timestamp(alert[k]).tz_convert(config.TIMEZONE).strftime("%a %H:%M")
                      for k in ("valid_from", "valid_to")]
            st.markdown(f"**{SEVERITY_BADGE[alert['severity']]} — {alert['level']}** "
                        f"· {window[0]} to {window[1]} · {alert['status']}")
            for column, (heading, key) in zip(st.columns(3), [
                    ("General public", "msg_public"), ("Sensitive groups", "msg_sensitive"),
                    ("Outdoor workers", "msg_outdoor")]):
                column.markdown(f"*{heading}*")
                column.write(alert[key])
            st.caption(f"Wording: {alert['source']}")

    st.subheader("Alert history")
    show_table(alerts, ["event_time", "hazard", "level", "severity", "status", "valid_from",
                        "valid_to", "peak_value", "threshold", "source"], "No alerts issued yet.")
    decisions = table("agent_decisions")
    st.subheader("Agent decisions")
    if len(decisions):
        chosen = st.multiselect("Agents", sorted(decisions["agent"].unique()))
        if chosen:
            decisions = decisions[decisions["agent"].isin(chosen)]
    show_table(decisions, ["event_time", "agent", "decision", "details", "run_id"],
               "No decisions logged yet.")
    st.subheader("LLM calls")
    calls = table("llm_calls")
    if len(calls):
        made = calls[calls["status"] != "skipped_no_key"]
        tiles = st.columns(4)
        tiles[0].metric("Calls made", len(made))
        tiles[1].metric("Success rate",
                        f"{(made['status'] == 'ok').mean():.0%}" if len(made) else "n/a")
        tiles[2].metric("Median latency",
                        f"{made['latency_ms'].median():.0f} ms" if len(made) else "n/a")
        tiles[3].metric("Skipped (no API key)", len(calls) - len(made))
    show_table(calls, ["event_time", "agent", "model", "status", "latency_ms", "prompt",
                       "response", "error"], "No LLM calls yet.")


def drift_tab(p: dict) -> None:
    state = memory()
    metrics = pd.DataFrame(state.get("drift_metrics", []))
    st.subheader("Latest drift check")
    if metrics.empty:
        st.info("The Drift Agent has not run yet.")
    else:
        st.caption(f"Checked {pd.Timestamp(state['drift_checked_at']).tz_convert(config.TIMEZONE):%d %b %H:%M}. "
                   "Bars show score divided by threshold; anything beyond 1 counts as drift.")
        columns = st.columns(2)
        for column, kind, title in ((columns[0], "data", "Data drift (live vs training features)"),
                                    (columns[1], "model", "Model drift (recent vs validation error)")):
            part = metrics[metrics["drift_type"] == kind]
            with column:
                if part.empty:
                    st.info("Model drift needs at least "
                            f"{config.MODEL_DRIFT_MIN_SAMPLES} forecasts whose hour has passed.")
                    continue
                ratio = part["score"] / part["threshold"]
                plot(charts.ranked(part["metric"], ratio, p, title, "score / threshold",
                                   highlight=list(part["drifted"]), threshold=1.0))
        st.dataframe(metrics.round(3), width="stretch", hide_index=True)

    st.subheader("Drift events")
    show_table(table("drift_log"), ["event_time", "metric", "drift_type", "score", "threshold",
                                    "action", "details"], "No drift events logged.")

    st.subheader("Live forecast accuracy")
    ledger, observed = table("forecast_ledger"), observations()
    scored = pd.DataFrame()
    if len(ledger) and len(observed):
        first = ledger.sort_values("event_time").drop_duplicates(["metric", "target_time"])
        metric = st.selectbox("Metric", [m for m in METRIC_LABELS if m in set(first["metric"])],
                              format_func=METRIC_LABELS.get, key="live_metric")
        rows = first[first["metric"] == metric].set_index("target_time").sort_index()
        actual = observed[metric].reindex(rows.index)
        scored = pd.DataFrame({"model": (rows["forecast"] - actual) ** 2,
                               "naive": (rows["naive"] - actual) ** 2}).dropna()
    if scored.empty:
        st.info("No forecast hour has been observed yet.")
    else:
        tiles = st.columns(3)
        tiles[0].metric("Live RMSE", f"{np.sqrt(scored['model'].mean()):.3f}")
        tiles[1].metric("Naive RMSE", f"{np.sqrt(scored['naive'].mean()):.3f}")
        tiles[2].metric("Hours scored", len(scored))
        rolling = np.sqrt(scored["model"].rolling("24h", min_periods=6).mean()).dropna()
        if len(rolling):
            plot(charts.series(local(rolling), p, "Rolling 24-hour RMSE", config.UNITS[metric]))

    st.subheader("Failed LLM calls")
    calls = table("llm_calls")
    show_table(calls[~calls["status"].isin(["ok", "skipped_no_key"])],
               ["event_time", "agent", "model", "status", "latency_ms", "error"],
               "No failed LLM calls recorded.")
    st.subheader("Failure log")
    show_table(table("failure_log"), ["event_time", "component", "error", "run_id"],
               "No failures recorded.")


def models_tab(p: dict) -> None:
    runs = table("training_runs")
    if runs.empty:
        st.info("No training run recorded yet.")
        return
    latest = runs[runs["event_time"] == runs["event_time"].max()]
    info = latest.iloc[0]
    st.caption(f"Latest run: {info['reason']} · validation "
               f"{info['val_start'].tz_convert(config.TIMEZONE):%d %b} to "
               f"{info['val_end'].tz_convert(config.TIMEZONE):%d %b %Y} · registry {info['model_version']}")
    metric = st.selectbox("Metric", list(METRIC_LABELS), format_func=METRIC_LABELS.get,
                          key="model_metric")
    part = latest[latest["metric"] == metric].sort_values("rmse")
    plot(charts.ranked(part["family"], part["rmse"], p, "Validation RMSE (lower is better)",
                       config.UNITS[metric], highlight=list(part["is_champion"] == 1)))
    view = part[["family", "rmse", "mae", "r2", "is_champion", "n_val"]].copy()
    if metric.startswith("wind_"):
        view["direction_mae_deg"] = part["direction_mae"]
    st.dataframe(view.round(4), width="stretch", hide_index=True)
    if metric == "rain":
        st.caption("For rain probability, RMSE² is the Brier score.")

    st.subheader("Champions")
    champions = runs[runs["is_champion"] == 1].sort_values("event_time")
    champions = champions.groupby("metric", as_index=False).last()
    naive = latest[latest["family"] == "naive"].set_index("metric")["rmse"]
    champions["naive_rmse"] = champions["metric"].map(naive)
    champions["improvement_over_naive_%"] = (1 - champions["rmse"] / champions["naive_rmse"]) * 100
    st.dataframe(champions[["metric", "family", "rmse", "naive_rmse", "improvement_over_naive_%",
                            "mae", "r2", "model_version"]].round(3), width="stretch", hide_index=True)
    st.subheader("Training history")
    history = runs.groupby(["run_id", "event_time", "reason", "model_version"], as_index=False).agg(
        replaced=("replaced", "sum"))
    show_table(history, ["event_time", "reason", "model_version", "replaced", "run_id"], "")


@st.cache_data(ttl=3600)
def autocorrelation(values: pd.Series, lags: int = 72) -> pd.Series:
    return pd.Series({lag: values.autocorr(lag) for lag in range(1, lags + 1)})


def eda_tab(p: dict) -> None:
    observed = observations()
    if observed.empty:
        st.info("No observations yet.")
        return
    options = ["aqi", "temperature", "precipitation", "humidity", "uv_index", "wind_speed"]
    metric = st.selectbox("Metric", options, format_func=METRIC_LABELS.get, key="eda_metric")
    unit = config.UNITS[metric]
    values = local(observed[metric])
    summary = values.describe().to_frame().T
    summary["missing_%"] = values.isna().mean() * 100
    summary["skew"] = values.skew()
    st.dataframe(summary.round(2), width="stretch", hide_index=True)
    plot(charts.series(values.resample("D").mean(), p, "Daily mean over the whole record", unit))
    columns = st.columns(2)
    with columns[0]:
        plot(charts.histogram(values.dropna(), p, "Distribution of hourly values", unit))
        hourly = values.groupby(values.index.hour).mean()
        plot(charts.bars(hourly.index, hourly, p, "Average by hour of day", unit,
                         hover="%{x}:00<br>%{y:.2f}<extra></extra>"))
    with columns[1]:
        monthly = values.groupby(values.index.month).mean()
        names = [pd.Timestamp(2000, m, 1).strftime("%b") for m in monthly.index]
        plot(charts.bars(names, monthly, p, "Average by month", unit))
        acf = autocorrelation(values)
        plot(charts.bars(acf.index, acf, p, "Autocorrelation by lag (hours)", "r",
                         hover="lag %{x} h<br>r = %{y:.2f}<extra></extra>"))
    if metric == "wind_speed":
        direction = (np.rad2deg(np.arctan2(-observed["wind_u"], -observed["wind_v"])) % 360).dropna()
        sectors = pd.Series(((direction + 22.5) // 45 % 8).astype(int)).value_counts(
            normalize=True).reindex(range(8), fill_value=0) * 100
        plot(charts.bars(["N", "NE", "E", "SE", "S", "SW", "W", "NW"], sectors, p,
                         "How often the wind blows from each direction", "% of hours"))
    plot(charts.correlation(observed[options + ["pm2_5", "pressure"]].corr(), p))


def explain_tab(p: dict) -> None:
    summary, samples = table("explanations"), table("shap_samples")
    if summary.empty:
        st.info("Explanations are produced by the training run.")
        return
    columns = st.columns(2)
    metric = columns[0].selectbox("Metric", list(METRIC_LABELS), format_func=METRIC_LABELS.get,
                                  key="shap_metric")
    part = summary[summary["metric"] == metric]
    if part.empty:
        st.info("No explanation stored for this metric.")
        return
    # The champion's explanation may come from an earlier run than the comparison forest.
    champion = part[part["is_champion"] == 1]
    families = {}
    if len(champion):
        latest = champion[champion["event_time"] == champion["event_time"].max()]
        families[f"{latest['family'].iloc[0]} (champion)"] = latest
    forest = part[(part["family"] == "random_forest") & (part["is_champion"] == 0)]
    if len(forest):
        families["random_forest (comparison)"] = forest[forest["event_time"] == forest["event_time"].max()]
    choice = columns[1].selectbox("Model", list(families))
    chosen = families[choice].sort_values("importance", ascending=False).head(15)
    plot(charts.ranked(chosen["feature"], chosen["importance"], p,
                       f"Mean absolute SHAP value ({chosen['method'].iloc[0]})",
                       config.UNITS[metric]))
    if metric in config.DELTA_TARGETS or "sarimax" in choice:
        st.caption("This model predicts the change from the current value, so SHAP values "
                   "describe what pushes the forecast above or below today's reading.")
    if "champion" in choice:
        points = samples[(samples["metric"] == metric) & (samples["run_id"] == chosen["run_id"].iloc[0])]
        if len(points):
            order = [f for f in chosen["feature"] if f in set(points["feature"])]
            plot(charts.beeswarm(points, order, p))


def main() -> None:
    st.title(f"{config.CITY}: 24-hour weather and air-quality forecast")
    if st.sidebar.button("Refresh data"):
        st.cache_data.clear()
        st.rerun()
    try:
        backend = store().name
    except Exception as exc:  # noqa: BLE001
        st.error(f"Cannot connect to the feature store: {type(exc).__name__}. Check the app secrets.")
        st.stop()
    st.sidebar.caption(f"Feature store: {backend}")
    p = palette()
    names = ["Forecast", "Agent Activity", "Drift & Reliability", "Models", "EDA", "Explainability"]
    renderers = [lambda: forecast_tab(p), activity_tab, lambda: drift_tab(p),
                 lambda: models_tab(p), lambda: eda_tab(p), lambda: explain_tab(p)]
    for tab, render in zip(st.tabs(names), renderers):
        with tab:
            try:
                render()
            except Exception as exc:  # noqa: BLE001 - one broken panel must not hide the rest
                st.error(f"This panel could not be loaded ({type(exc).__name__}: {exc}).")


main()
