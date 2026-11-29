"""Fixed hazard rules for all six metrics and the audience messages for each.

Thresholds follow commonly published guidance: US EPA AQI categories, WHO UV
index bands, the US NWS heat index, and conventional rain-rate and Beaufort wind
classes. Rules decide *whether* there is an alert; a language model may only
rephrase the messages.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

SEVERITY_NAMES = {1: "advisory", 2: "warning", 3: "severe", 4: "extreme"}


@dataclass(frozen=True)
class Rule:
    hazard: str  # stable identifier, used to recognise a continuing hazard
    metric: str
    column: str
    levels: tuple  # ((threshold, severity, label), ...) from mildest to worst
    above: bool = True


RULES = [
    Rule("air_pollution", "aqi", "aqi",
         ((101, 1, "Air unhealthy for sensitive groups"), (151, 2, "Unhealthy air"),
          (201, 3, "Very unhealthy air"), (301, 4, "Hazardous air"))),
    Rule("heat", "temperature", "heat_index",
         ((39, 1, "Hot conditions"), (41, 2, "Dangerous heat"), (46, 3, "Severe heat"),
          (54, 4, "Extreme heat"))),
    Rule("cold", "temperature", "temperature",
         ((10, 1, "Cold conditions"), (5, 2, "Severe cold")), above=False),
    # Calibrated hourly probabilities for a rare event stay low: over the last
    # training year the model never exceeded 40%, while 20% (about three times the
    # 7% base rate) caught rain days with high precision.
    Rule("rain_likely", "precipitation", "rain_probability",
         ((20, 1, "Rain possible"),)),
    Rule("heavy_rain", "precipitation", "precipitation",
         ((2.5, 1, "Moderate to heavy rain"), (7.6, 2, "Heavy rain"), (50, 3, "Torrential rain"))),
    Rule("daily_rain", "precipitation", "precipitation_24h",
         ((30, 2, "Flooding risk from accumulated rain"), (100, 3, "Severe flooding risk"))),
    Rule("humid_heat", "humidity", "humid_heat",
         ((80, 1, "Oppressive humidity"), (90, 2, "Dangerous humid heat"))),
    Rule("dry_air", "humidity", "humidity",
         ((15, 1, "Very dry air"),), above=False),
    Rule("uv", "uv_index", "uv_index",
         ((6, 1, "High UV"), (8, 2, "Very high UV"), (11, 3, "Extreme UV"))),
    Rule("wind", "wind", "wind_speed",
         ((10.8, 1, "Strong wind"), (13.9, 2, "Near-gale wind"), (17.2, 3, "Gale-force wind"))),
]

MESSAGES = {
    "air_pollution": (
        "Limit long or intense outdoor activity while air quality is poor; keep windows closed at peak hours.",
        "People with asthma, heart or lung disease, children, older adults and pregnant people should stay indoors and keep medication at hand.",
        "Wear a well-fitted N95/FFP2 respirator, move heavy work away from traffic and take breaks indoors.",
    ),
    "heat": (
        "Drink water regularly, avoid direct sun in the afternoon and check on neighbours.",
        "Older adults, infants and people with chronic illness should stay in cooled or shaded places and seek help for dizziness or confusion.",
        "Schedule heavy work for cooler hours, rest in shade at least every hour and drink water every 15 to 20 minutes.",
    ),
    "cold": (
        "Dress in layers, especially overnight and early in the morning.",
        "Keep older adults, infants and people with heart or breathing conditions warm.",
        "Wear warm layers and take warm breaks during early and night shifts.",
    ),
    "rain_likely": (
        "Carry rain protection and allow extra travel time.",
        "Arrange medicines and essential errands before the rain starts.",
        "Secure materials and plan for slippery surfaces.",
    ),
    "heavy_rain": (
        "Avoid flooded roads and underpasses and stay clear of fallen power lines.",
        "People with limited mobility in low-lying areas should prepare to move to higher ground.",
        "Stop work near drains, excavations and live electrical equipment while rain is heavy.",
    ),
    "daily_rain": (
        "Prepare for urban flooding: charge phones, store drinking water and avoid unnecessary travel.",
        "Households in low-lying areas with older or disabled members should plan an early move.",
        "Suspend outdoor work in flood-prone areas and keep away from standing water near cables.",
    ),
    "humid_heat": (
        "Sweat evaporates slowly in this humidity; slow down, stay ventilated and drink water.",
        "People with heart or breathing conditions should limit exertion and use fans or cooling.",
        "Increase rest breaks, drink electrolytes and watch co-workers for heat illness.",
    ),
    "dry_air": (
        "Drink water and be careful with open flames.",
        "Very dry air can irritate airways; people with asthma should keep inhalers handy.",
        "Stay hydrated and protect eyes and skin from dust.",
    ),
    "uv": (
        "Use SPF 30+ sunscreen, a hat and shade around midday.",
        "Keep young children and people with sun-sensitive skin or medication out of midday sun.",
        "Cover skin, wear UV-rated eye protection and reapply sunscreen every two hours.",
    ),
    "wind": (
        "Secure loose objects and take care on two-wheelers.",
        "Older adults should avoid walking in exposed areas; blowing dust may affect breathing.",
        "Do not work at height or on scaffolding while strong winds last.",
    ),
}


def heat_index_c(temperature, humidity):
    """US NWS heat index (Rothfusz regression), in °C."""
    t = np.asarray(temperature, dtype="float64") * 9 / 5 + 32
    rh = np.asarray(humidity, dtype="float64")
    simple = 0.5 * (t + 61 + (t - 68) * 1.2 + rh * 0.094)
    full = (-42.379 + 2.04901523 * t + 10.14333127 * rh - 0.22475541 * t * rh
            - 0.00683783 * t * t - 0.05481717 * rh * rh + 0.00122874 * t * t * rh
            + 0.00085282 * t * rh * rh - 0.00000199 * t * t * rh * rh)
    dry = (rh < 13) & (t >= 80) & (t <= 112)
    full = np.where(dry, full - (13 - rh) / 4 * np.sqrt(np.clip(17 - np.abs(t - 95), 0, None) / 17),
                    full)
    index = np.where((simple + t) / 2 >= 80, full, simple)
    return (index - 32) * 5 / 9


def derived_columns(forecast: pd.DataFrame) -> pd.DataFrame:
    """``forecast`` is indexed by target time with one column per metric.

    ``rain_probability`` must be given in percent.
    """
    out = forecast.copy()
    out["heat_index"] = heat_index_c(out["temperature"], out["humidity"])
    # Humid heat is only hazardous when it is also warm.
    out["humid_heat"] = out["humidity"].where(out["temperature"] >= 30, 0.0)
    out["precipitation_24h"] = out["precipitation"].rolling(24, min_periods=1).sum()
    return out


def evaluate(forecast: pd.DataFrame) -> list[dict]:
    """Return one alert per hazard that is forecast anywhere in the window."""
    data = derived_columns(forecast)
    alerts = []
    for rule in RULES:
        series = data[rule.column].dropna()
        if series.empty:
            continue
        peak = series.max() if rule.above else series.min()
        reached = [lv for lv in rule.levels if (peak >= lv[0] if rule.above else peak <= lv[0])]
        if not reached:
            continue
        threshold, severity, label = max(reached, key=lambda lv: lv[1])
        first = rule.levels[0][0]
        hours = series.index[series >= first] if rule.above else series.index[series <= first]
        public, sensitive, outdoor = MESSAGES[rule.hazard]
        alerts.append({
            "hazard": rule.hazard, "metric": rule.metric, "level": label, "severity": severity,
            "peak_value": float(peak), "threshold": float(threshold),
            "peak_time": series.idxmax() if rule.above else series.idxmin(),
            "valid_from": hours.min(), "valid_to": hours.max(),
            "msg_public": public, "msg_sensitive": sensitive, "msg_outdoor": outdoor,
            "source": "template",
        })
    return sorted(alerts, key=lambda a: -a["severity"])
