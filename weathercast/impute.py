"""Causal gap filling: a value is only ever filled from the past.

1. Reindex to a complete hourly grid, so API outages become visible gaps.
2. First 3 hours of a gap: carry the last observation forward.
3. Rest of a longer gap: same hour on the previous day (up to 3 days back).
4. Still missing: mean of the same hour over the preceding 14 days.
5. Last resort: carry forward without limit.

Precipitation is the exception. Rain is intermittent, so carrying it forward
would invent storms; missing precipitation is filled with 0 mm.

Every filled cell is flagged in ``<variable>_imputed`` so training and scoring
can exclude imputed targets.
"""

from __future__ import annotations

import pandas as pd

from .fusion import FUSED_COLUMNS

SHORT_GAP_H = 3


def hourly_grid(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return frame
    grid = pd.date_range(frame.index.min(), frame.index.max(), freq="h")
    return frame.reindex(grid)


def impute(fused: pd.DataFrame) -> pd.DataFrame:
    frame = hourly_grid(fused.sort_index())
    out = frame.copy()
    flags = {}
    for column in FUSED_COLUMNS:
        series = frame[column]
        flags[f"{column}_imputed"] = series.isna().astype("float64")
        if column == "precipitation":
            out[column] = series.fillna(0.0)
            continue
        filled = series.ffill(limit=SHORT_GAP_H)
        for days in (1, 2, 3):
            filled = filled.fillna(series.shift(24 * days))
        if filled.isna().any():
            same_hour = pd.concat([series.shift(24 * d) for d in range(1, 15)], axis=1).mean(axis=1)
            filled = filled.fillna(same_hour)
        out[column] = filled.ffill()
    return pd.concat([out, pd.DataFrame(flags, index=out.index)], axis=1)
