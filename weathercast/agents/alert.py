"""Alert Agent: fixed rules decide hazards; an LLM may reword new alerts."""

from __future__ import annotations

import json

import pandas as pd

from .. import config
from .context import Context, GraphState, local_time
from .llm import InvalidOutput, check_grounded, parse_json
from .rules import SEVERITY_NAMES, evaluate

AGENT = "alert"
# A hazard that disappears for less than this is the same episode when it returns.
EPISODE_GAP_H = 6
AUDIENCES = ("public", "sensitive", "outdoor")

SYSTEM = (
    "You write short hazard alerts for residents of {city}. Rewrite the draft advice for three "
    "audiences: public, sensitive (people with health conditions, children, older adults) and "
    "outdoor (outdoor workers). Use plain English, at most two sentences per audience. Keep every "
    "safety action from the draft. Use only numbers and times that appear in the facts, written "
    "exactly as given. Reply with JSON only: "
    '{{"alerts": [{{"hazard": "...", "public": "...", "sensitive": "...", "outdoor": "..."}}]}}'
)

UNIT_BY_HAZARD = {
    "air_pollution": "US AQI", "heat": "°C heat index", "cold": "°C", "rain_likely": "% chance",
    "heavy_rain": "mm in an hour", "daily_rain": "mm in 24 hours", "humid_heat": "% humidity",
    "dry_air": "% humidity", "uv": "UV index", "wind": "m/s",
}


def classify(alerts: list, active: dict, now: pd.Timestamp) -> tuple[list, dict]:
    """Label each alert new/escalated/continuing and return the updated episode memory."""
    memory = {
        hazard: entry for hazard, entry in active.items()
        if now - pd.Timestamp(entry["last_seen"]) <= pd.Timedelta(hours=EPISODE_GAP_H)
    }
    labelled = []
    for alert in alerts:
        previous = memory.get(alert["hazard"])
        if previous is None:
            status = "new"
        elif alert["severity"] > previous["severity"]:
            status = "escalated"
        else:
            status = "continuing"
        labelled.append(alert | {"status": status})
    return labelled, memory


def _facts(alert: dict) -> dict:
    return {
        "hazard": alert["hazard"], "level": alert["level"],
        "severity": SEVERITY_NAMES[alert["severity"]],
        "peak": f"{alert['peak_value']:.0f} {UNIT_BY_HAZARD[alert['hazard']]}",
        "from": local_time(alert["valid_from"]), "until": local_time(alert["valid_to"]),
        "draft": {a: alert[f"msg_{a}"] for a in AUDIENCES},
    }


def rewrite(ctx: Context, alerts: list) -> list:
    facts = json.dumps({"city": config.CITY, "alerts": [_facts(a) for a in alerts]},
                       ensure_ascii=False)
    wanted = {a["hazard"] for a in alerts}

    def validate(text: str) -> dict:
        items = parse_json(text).get("alerts")
        if not isinstance(items, list):
            raise InvalidOutput("'alerts' list is missing")
        messages = {}
        for item in items:
            if not isinstance(item, dict) or item.get("hazard") not in wanted:
                continue
            texts = [str(item.get(a, "")).strip() for a in AUDIENCES]
            if not all(15 <= len(t) <= 500 for t in texts):
                raise InvalidOutput(f"missing or oversized message for {item.get('hazard')}")
            check_grounded(" ".join(texts), facts)
            messages[item["hazard"]] = texts
        if set(messages) != wanted:
            raise InvalidOutput(f"hazards missing from reply: {sorted(wanted - set(messages))}")
        return messages

    messages, model = ctx.llm.complete(AGENT, SYSTEM.format(city=config.CITY), facts, validate)
    if messages is None:
        ctx.decide(AGENT, "used template messages", reason=model)
        return alerts
    ctx.decide(AGENT, "used LLM messages", model=model, hazards=sorted(wanted))
    return [a | {f"msg_{aud}": text for aud, text in zip(AUDIENCES, messages[a["hazard"]])}
              | {"source": model} for a in alerts]


def alert_node(ctx: Context, state: GraphState) -> dict:
    forecast = state.get("forecast")
    if forecast is None:
        ctx.decide(AGENT, "skipped: no forecast")
        return {}
    memory = dict(state.get("memory", {}))
    alerts, episodes = classify(evaluate(forecast), memory.get("active_alerts", {}), ctx.now)
    fresh = [a for a in alerts if a["status"] != "continuing"]
    if fresh:
        fresh = rewrite(ctx, fresh)
    by_hazard = {a["hazard"]: a for a in fresh}

    rows, current = [], []
    for alert in alerts:
        hazard = alert["hazard"]
        previous = episodes.get(hazard, {})
        if hazard in by_hazard:
            alert = by_hazard[hazard]
            rows.append({k: v for k, v in alert.items() if k != "peak_time"}
                        | {"id": f"{ctx.run_id}|{hazard}", "event_time": ctx.now,
                           "run_id": ctx.run_id})
        else:  # keep the wording already published for this episode
            alert = alert | previous.get("messages", {})
        messages = {f"msg_{a}": alert[f"msg_{a}"] for a in AUDIENCES} | {"source": alert["source"]}
        episodes[hazard] = {
            "severity": max(alert["severity"], previous.get("severity", 0)),
            "last_seen": ctx.now.isoformat(), "messages": messages}
        current.append(alert)

    ctx.store.upsert("alerts", pd.DataFrame(rows))
    memory["active_alerts"] = episodes
    memory["current_alerts"] = [
        {k: (v.isoformat() if isinstance(v, pd.Timestamp) else v) for k, v in a.items()}
        for a in current]
    ctx.decide(
        AGENT, f"{len(current)} hazards in forecast, {len(fresh)} new or escalated",
        hazards={a["hazard"]: f"{a['level']} ({a['status']})" for a in current})
    return {"alerts": current, "new_alerts": fresh, "memory": memory}
