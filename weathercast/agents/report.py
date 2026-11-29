"""Weather Report Agent: one news-style report from the forecast and alerts."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .. import config
from ..fusion import wind_components, wind_direction
from .context import Context, GraphState, local_time
from .llm import InvalidOutput, check_grounded, parse_json

AGENT = "report"
COMPASS = ["north", "north-east", "east", "south-east", "south", "south-west", "west", "north-west"]
AQI_BANDS = [(50, "good"), (100, "moderate"), (150, "unhealthy for sensitive groups"),
             (200, "unhealthy"), (300, "very unhealthy"), (10_000, "hazardous")]

SYSTEM = (
    "You are a broadcast weather journalist. Write one news-style report about the next 24 hours "
    "using only the JSON facts. Cover air quality, temperature, rain, humidity, UV and wind, then "
    "any active alerts and what people should do. 120 to 220 words in 2 to 4 paragraphs. Use only "
    "numbers and times that appear in the facts, written exactly as given; do not convert units or "
    'invent figures. Reply with JSON only: {"headline": "...", "body": "..."}'
)


def aqi_category(value: float) -> str:
    return next(label for limit, label in AQI_BANDS if value <= limit)


def compass(degrees: float) -> str:
    return COMPASS[int((degrees + 22.5) // 45) % 8]


def build_facts(forecast: pd.DataFrame, alerts: list) -> dict:
    def span(column, digits=0):
        series = forecast[column]
        return {"low": round(float(series.min()), digits) or 0,
                "high": round(float(series.max()), digits) or 0,
                "high_at": local_time(series.idxmax())}

    u, v = wind_components(forecast["wind_speed"], forecast["wind_direction"])
    prevailing = float(wind_direction(np.mean(u), np.mean(v)))
    aqi = span("aqi")
    return {
        "city": config.CITY,
        "period": f"{local_time(forecast.index.min())} to {local_time(forecast.index.max())}",
        "air_quality_index": aqi | {"worst_category": aqi_category(aqi["high"])},
        "temperature_celsius": span("temperature"),
        "rain": {"total_mm": round(float(forecast["precipitation"].sum()), 1),
                 "highest_chance_percent": round(float(forecast["rain_probability"].max()))},
        "humidity_percent": span("humidity"),
        "uv_index": span("uv_index"),
        "wind": {"strongest_metres_per_second": round(float(forecast["wind_speed"].max()), 1),
                 "mostly_from_the": compass(prevailing)},
        "alerts": [{"level": a["level"], "from": local_time(a["valid_from"]),
                    "until": local_time(a["valid_to"]), "advice": a["msg_public"]}
                   for a in alerts],
    }


def template_report(facts: dict) -> dict:
    aqi, temp = facts["air_quality_index"], facts["temperature_celsius"]
    rain, humidity = facts["rain"], facts["humidity_percent"]
    uv, wind = facts["uv_index"], facts["wind"]
    if rain["highest_chance_percent"] >= 20 or rain["total_mm"] >= 1:
        sky = (f"Rain is possible, with the chance peaking at {rain['highest_chance_percent']}% "
               f"and about {rain['total_mm']} mm expected in total.")
    else:
        sky = (f"Little or no rain is expected: the highest hourly chance is "
               f"{rain['highest_chance_percent']}%.")
    body = [
        f"{facts['city']} can expect temperatures between {temp['low']:.0f}°C and "
        f"{temp['high']:.0f}°C from {facts['period']}, warmest around {temp['high_at']}. {sky}",
        f"Humidity will range from {humidity['low']:.0f}% to {humidity['high']:.0f}%. Winds blow "
        f"mostly from the {wind['mostly_from_the']}, reaching up to "
        f"{wind['strongest_metres_per_second']} m/s, and the UV index peaks at "
        f"{uv['high']:.0f} around {uv['high_at']}.",
        f"The air quality index will run between {aqi['low']:.0f} and {aqi['high']:.0f}, at worst "
        f"{aqi['worst_category']} around {aqi['high_at']}.",
    ]
    if facts["alerts"]:
        body.append("Alerts: " + " ".join(
            f"{a['level']} ({a['from']} to {a['until']}). {a['advice']}" for a in facts["alerts"]))
    else:
        body.append("No hazard alerts are in force.")
    headline = (f"{facts['city']}: {facts['alerts'][0]['level'].lower()} in the next 24 hours"
                if facts["alerts"] else
                f"{facts['city']}: high of {temp['high']:.0f}°C, no hazards forecast")
    return {"headline": headline, "body": "\n\n".join(body)}


def write_report(ctx: Context, forecast: pd.DataFrame, alerts: list) -> dict:
    facts = build_facts(forecast, alerts)
    payload = json.dumps(facts, ensure_ascii=False)

    def validate(text: str) -> dict:
        reply = parse_json(text)
        headline, body = str(reply.get("headline", "")).strip(), str(reply.get("body", "")).strip()
        if not 10 <= len(headline) <= 160:
            raise InvalidOutput("headline missing or too long")
        words = len(body.split())
        if not 80 <= words <= 320:
            raise InvalidOutput(f"report has {words} words")
        check_grounded(f"{headline} {body}", payload)
        return {"headline": headline, "body": body}

    reply, model = ctx.llm.complete(AGENT, SYSTEM, payload, validate)
    if reply is None:
        ctx.decide(AGENT, "used template report", reason=model)
        return template_report(facts) | {"source": "template"}
    return reply | {"source": model}


def report_reason(ctx: Context, state: GraphState) -> str:
    """Why a report should be written now, or an empty string."""
    if state.get("forecast") is None:
        return ""
    if state.get("new_alerts"):
        return "new alert: " + ", ".join(a["hazard"] for a in state["new_alerts"])
    if state.get("mode") == "daily":
        return "daily run"
    today = str(ctx.now.tz_convert(config.TIMEZONE).date())
    if state.get("memory", {}).get("last_report_date") != today:
        return "first run of the day"
    return ""


def report_node(ctx: Context, state: GraphState) -> dict:
    reason = report_reason(ctx, state)
    report = write_report(ctx, state["forecast"], state.get("alerts", []))
    ctx.store.upsert("weather_reports", pd.DataFrame([report | {
        "id": f"{ctx.run_id}|report", "event_time": ctx.now, "run_id": ctx.run_id,
        "reason": reason}]))
    memory = dict(state.get("memory", {}))
    memory["last_report_date"] = str(ctx.now.tz_convert(config.TIMEZONE).date())
    ctx.decide(AGENT, "published weather report", reason=reason, source=report["source"])
    return {"report": report, "memory": memory}
