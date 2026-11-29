"""US EPA Air Quality Index from particulate concentrations (2024 PM2.5 table)."""

from __future__ import annotations

import math

# (concentration low, concentration high, index low, index high)
PM25 = [
    (0.0, 9.0, 0, 50),
    (9.1, 35.4, 51, 100),
    (35.5, 55.4, 101, 150),
    (55.5, 125.4, 151, 200),
    (125.5, 225.4, 201, 300),
    (225.5, 325.4, 301, 500),
]
PM10 = [
    (0, 54, 0, 50),
    (55, 154, 51, 100),
    (155, 254, 101, 150),
    (255, 354, 151, 200),
    (355, 424, 201, 300),
    (425, 604, 301, 500),
]


def _sub_index(value: float, table: list, decimals: int) -> float:
    if value is None or math.isnan(value) or value < 0:
        return math.nan
    scale = 10 ** decimals
    value = math.floor(value * scale) / scale  # EPA truncates before lookup
    for c_low, c_high, i_low, i_high in table:
        if value <= c_high:
            value = max(value, c_low)
            return round((i_high - i_low) / (c_high - c_low) * (value - c_low) + i_low)
    return 500.0


def us_aqi(pm2_5: float = math.nan, pm10: float = math.nan) -> float:
    """Highest particulate sub-index, or NaN when neither is available.

    Applied to instantaneous concentrations, so it reacts faster than the
    24-hour-average AQI that agencies publish.
    """
    indices = [i for i in (_sub_index(pm2_5, PM25, 1), _sub_index(pm10, PM10, 0)) if not math.isnan(i)]
    return float(max(indices)) if indices else math.nan
