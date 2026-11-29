"""Forecast Agent: latest features + champion models -> 24-hour forecast, logged to the ledger."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .. import config
from ..features import feature_columns
from ..fusion import wind_direction
from ..models.common import naive_forecast
from ..registry import predict_champion
from .context import Context, GraphState

AGENT = "forecast"
STALE_AFTER = pd.Timedelta(hours=3)


def latest_origins(frame: pd.DataFrame) -> pd.DatetimeIndex:
    """Rows of the final 24 hours (these have no target yet) with complete features."""
    complete = frame.index[frame[feature_columns()].notna().all(axis=1)]
    if complete.empty:
        return complete
    return complete[complete > complete.max() - pd.Timedelta(hours=config.HORIZON)]


def build_forecast(ctx: Context, frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return ``(wide forecast, ledger rows)``."""
    origins = latest_origins(frame)
    targets_at = origins + pd.Timedelta(hours=config.HORIZON)
    predictions = {t: predict_champion(ctx.bundle, frame, origins, t) for t in config.TARGETS}
    naive = {t: naive_forecast(frame, origins, t) for t in config.TARGETS}
    predictions["wind_direction"] = wind_direction(predictions["wind_u"], predictions["wind_v"])
    naive["wind_direction"] = wind_direction(naive["wind_u"], naive["wind_v"])

    ledger = []
    for metric, values in predictions.items():
        source = "wind_u" if metric == "wind_direction" else metric
        champion = ctx.bundle["champions"][source]
        family = champion["family"]
        if metric == "wind_direction":
            family = "+".join(sorted({family, ctx.bundle["champions"]["wind_v"]["family"]}))
        for origin, target_time, value, baseline in zip(origins, targets_at, values, naive[metric]):
            ledger.append({
                "id": f"{ctx.run_id}|{metric}|{target_time:%Y%m%d%H}", "event_time": ctx.now,
                "run_id": ctx.run_id, "origin_time": origin, "target_time": target_time,
                "horizon": config.HORIZON, "metric": metric, "forecast": float(value),
                "naive": float(baseline), "model_family": family,
                "model_version": f"v{ctx.model_version}"})

    wide = pd.DataFrame(predictions, index=targets_at)
    wide["rain_probability"] = np.round(wide.pop("rain") * 100, 1)
    return wide, pd.DataFrame(ledger)


def forecast_node(ctx: Context, state: GraphState) -> dict:
    if ctx.bundle is None:
        ctx.decide(AGENT, "skipped: no model in the registry")
        ctx.fail(AGENT, "No registered model. Run `python -m weathercast train`.")
        return {}
    frame = ctx.features()
    if frame.empty or latest_origins(frame).empty:
        ctx.decide(AGENT, "skipped: no usable features")
        ctx.fail(AGENT, "The feature store has no complete feature rows")
        return {}
    newest = latest_origins(frame).max()
    age = ctx.now - newest
    if age > STALE_AFTER:
        ctx.decide(AGENT, "input data is stale", latest_observation=newest,
                   age_hours=round(age.total_seconds() / 3600, 1))
        ctx.fail(AGENT, f"Latest features are {age} old")
    wide, ledger = build_forecast(ctx, frame)
    ctx.store.upsert("forecast_ledger", ledger)
    ctx.decide(
        AGENT, f"issued {len(wide)}-hour forecast", model_version=ctx.model_version,
        origin=newest, champions={t: c["family"] for t, c in ctx.bundle["champions"].items()},
        ledger_rows=len(ledger))
    return {"forecast": wide}
