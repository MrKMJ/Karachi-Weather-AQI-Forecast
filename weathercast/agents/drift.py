"""Drift Agent: data drift and model drift, team alerts and extra training runs."""

from __future__ import annotations

import json
import logging
import os

import numpy as np
import pandas as pd
import requests

from .. import config
from ..drift_stats import drift_score, scales, seasonal_reference
from ..features import observed_values
from ..metrics import regression_scores
from ..utils import redact
from .context import Context, GraphState

AGENT = "drift"
TRAIN_WORKFLOW = "train.yml"
log = logging.getLogger(__name__)


def data_drift(bundle: dict, observed: pd.DataFrame) -> list[dict]:
    """Live features (last 7 days) versus season-matched training features."""
    reference = bundle["drift_reference"]
    end = observed.index.max()
    start = end - pd.Timedelta(hours=config.DATA_DRIFT_WINDOW_H - 1)
    base = seasonal_reference(reference, start, end)
    spread = scales(reference)
    results = []
    for variable in reference.columns:
        score = drift_score(observed.loc[start:end, variable], base[variable], spread[variable])
        if np.isfinite(score):
            threshold = bundle["drift_thresholds"][variable]
            results.append({"metric": variable, "drift_type": "data", "score": score,
                            "threshold": threshold, "drifted": score > threshold})
    return results


def model_drift(bundle: dict, ledger: pd.DataFrame, observed: pd.DataFrame) -> list[dict]:
    """Error of matured forecasts (last 72 hours) versus the usual validation error."""
    if ledger.empty:
        return []
    end = observed.index.max()
    start = end - pd.Timedelta(hours=config.MODEL_DRIFT_WINDOW_H)
    matured = ledger[(ledger["target_time"] > start) & (ledger["target_time"] <= end)]
    # One score per hour: the first forecast issued for it.
    matured = matured.sort_values("event_time").drop_duplicates(["metric", "target_time"])
    results = []
    for target, champion in bundle["champions"].items():
        rows = matured[matured["metric"] == target]
        if rows.empty:
            continue
        actual = observed[target].reindex(pd.DatetimeIndex(rows["target_time"]))
        scores = regression_scores(actual.to_numpy(), rows["forecast"].to_numpy())
        if scores["n"] < config.MODEL_DRIFT_MIN_SAMPLES:
            continue
        usual = max(champion["rmse"], config.MODEL_DRIFT_RMSE_FLOOR[target])
        ratio = scores["rmse"] / usual
        results.append({
            "metric": target, "drift_type": "model", "score": ratio,
            "threshold": config.MODEL_DRIFT_RATIO, "drifted": ratio > config.MODEL_DRIFT_RATIO,
            "recent_rmse": scores["rmse"], "usual_rmse": usual, "samples": scores["n"]})
    return results


def _older_than_cooldown(stamp: str | None, now: pd.Timestamp) -> bool:
    return stamp is None or now - pd.Timestamp(stamp) >= pd.Timedelta(hours=config.TRAIN_COOLDOWN_H)


def request_training(ctx: Context, reason: str, memory: dict) -> str:
    """Start the training workflow on GitHub, or queue the request for a local run."""
    if config.GITHUB_TOKEN and config.GITHUB_REPOSITORY:
        url = (f"https://api.github.com/repos/{config.GITHUB_REPOSITORY}/actions/workflows/"
               f"{TRAIN_WORKFLOW}/dispatches")
        try:
            response = requests.post(
                url, timeout=30,
                headers={"Authorization": f"Bearer {config.GITHUB_TOKEN}",
                         "Accept": "application/vnd.github+json"},
                json={"ref": config.GITHUB_REF_NAME, "inputs": {"reason": reason[:200]}})
            response.raise_for_status()
        except requests.RequestException as exc:
            ctx.fail("drift.training_trigger", exc)
            return "training trigger failed"
        memory["last_training_request"] = ctx.now.isoformat()
        return "training workflow dispatched"
    memory["pending_training"] = reason
    memory["last_training_request"] = ctx.now.isoformat()
    return "training queued"


def notify_team(ctx: Context, message: str) -> str:
    if os.environ.get("GITHUB_ACTIONS"):
        # Shows up on the workflow run page even when no webhook is configured.
        print(f"::warning title=Forecast drift::{message}", flush=True)
    log.warning("%s", message)
    if not config.TEAM_WEBHOOK_URL:
        return "team alert recorded"
    try:
        # "text" suits Slack, "content" suits Discord.
        requests.post(config.TEAM_WEBHOOK_URL, json={"text": message, "content": message[:1900]},
                      timeout=20).raise_for_status()
    except requests.RequestException as exc:
        ctx.fail("drift.webhook", redact(str(exc).replace(config.TEAM_WEBHOOK_URL, "<webhook>")))
        return "team alert recorded (webhook failed)"
    return "team alert sent"


def drift_node(ctx: Context, state: GraphState) -> dict:
    raw = ctx.raw()
    if ctx.bundle is None or raw.empty:
        ctx.decide(AGENT, "skipped: no model or no observations")
        return {}
    observed = observed_values(raw)
    observed = observed.reindex(pd.date_range(observed.index.min(), observed.index.max(), freq="h"))
    results = data_drift(ctx.bundle, observed) + model_drift(
        ctx.bundle, ctx.store.read("forecast_ledger"), observed)

    memory = dict(state.get("memory", {}))
    logged = dict(memory.get("drift_logged", {}))
    drifted = [r for r in results if r["drifted"]]
    # Report a persisting drift once per cool-down period, not every hour.
    events = [r for r in drifted
              if _older_than_cooldown(logged.get(f"{r['drift_type']}:{r['metric']}"), ctx.now)]
    rows = []
    if events:
        summary = "; ".join(
            f"{e['drift_type']} drift in {e['metric']} (score {e['score']:.2f} > "
            f"{e['threshold']:.2f})" for e in events)
        if _older_than_cooldown(memory.get("last_training_request"), ctx.now):
            training = request_training(ctx, f"drift: {summary}", memory)
        else:
            training = f"training already requested at {memory['last_training_request']}"
        action = f"{notify_team(ctx, f'[{config.CITY} forecast] {summary}. {training}.')}; {training}"
        for e in events:
            key = f"{e['drift_type']}:{e['metric']}"
            logged[key] = ctx.now.isoformat()
            rows.append({
                "id": f"{ctx.run_id}|{key}", "event_time": ctx.now, "run_id": ctx.run_id,
                "metric": e["metric"], "drift_type": e["drift_type"], "score": e["score"],
                "threshold": e["threshold"], "action": action,
                "details": json.dumps({k: v for k, v in e.items() if k.endswith(("rmse", "samples"))})})
        ctx.store.upsert("drift_log", pd.DataFrame(rows))
        ctx.decide(AGENT, f"{len(events)} drift event(s): {action}", events=summary)
    elif drifted:
        ctx.decide(AGENT, "drift persists; already reported",
                   metrics=[f"{r['drift_type']}:{r['metric']}" for r in drifted])
    else:
        ctx.decide(AGENT, "no drift", checks=len(results),
                   model_checks=sum(r["drift_type"] == "model" for r in results))

    memory["drift_logged"] = logged
    memory["drift_metrics"] = [
        {k: (bool(v) if k == "drifted" else v) for k, v in r.items()} for r in results]
    memory["drift_checked_at"] = ctx.now.isoformat()
    return {"drift_events": rows, "memory": memory}
