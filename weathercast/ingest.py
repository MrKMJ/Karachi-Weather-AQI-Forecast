"""Feature pipeline: fetch -> fuse -> impute -> engineer -> store.

The hourly run and the historical back-fill share this code path; they differ
only in the time range requested.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from . import config
from .features import build_features
from .fusion import RAW_COLUMNS, combine_sources, merge_raw
from .sources import aqicn, openmeteo, openweather
from .store import Store
from .utils import epoch_seconds, new_id, redact, utcnow

log = logging.getLogger(__name__)


def to_table(frame: pd.DataFrame) -> pd.DataFrame:
    """UTC-indexed frame -> table rows keyed by epoch seconds."""
    return frame.assign(ts=epoch_seconds(frame.index), event_time=frame.index).reset_index(drop=True)


def from_table(rows: pd.DataFrame) -> pd.DataFrame:
    frame = rows.set_index(pd.DatetimeIndex(rows["event_time"]).tz_convert("UTC")
                           .as_unit("ns"))
    frame.index.name = None
    return frame.drop(columns=["ts", "event_time"]).sort_index()


def failure_row(run_id: str, component: str, error: object) -> dict:
    return {"id": new_id("fail-"), "event_time": utcnow(), "run_id": run_id,
            "component": component, "error": redact(error)}


def collect(start: pd.Timestamp, end: pd.Timestamp) -> tuple[dict, list]:
    """Query every configured source. A failing source is reported, not fatal."""
    live = utcnow() - end < pd.Timedelta(hours=2)
    sources: dict[str, list] = {"openmeteo": [], "openweather": [], "aqicn": []}
    failures: list[tuple[str, str]] = []

    def attempt(source: str, name: str, call):
        try:
            frame = call()
            if not frame.empty:
                sources[source].append(frame)
        except Exception as exc:  # noqa: BLE001 - one source must not stop the others
            log.warning("%s failed: %s", name, redact(exc))
            failures.append((name, redact(exc)))

    attempt("openmeteo", "openmeteo.weather", lambda: openmeteo.fetch_weather(start, end))
    attempt("openmeteo", "openmeteo.air_quality", lambda: openmeteo.fetch_air(start, end))
    if openweather.enabled():
        cursor = start
        while cursor < end:
            stop = min(cursor + pd.Timedelta(days=180), end)
            attempt("openweather", "openweather.air_pollution",
                    lambda a=cursor, b=stop: openweather.fetch_pollution(a, b))
            cursor = stop
        if live:
            attempt("openweather", "openweather.weather", openweather.fetch_current_weather)
    if live and aqicn.enabled():
        attempt("aqicn", "aqicn.feed", aqicn.fetch_current)

    merged = {}
    for source, frames in sources.items():
        if frames:
            # Frames from one source may cover different variables for the same hour.
            combined = frames[0]
            for frame in frames[1:]:
                combined = combined.combine_first(frame)
            merged[source] = combined
    return merged, failures


def _changed_rows(before: pd.DataFrame, after: pd.DataFrame) -> pd.DataFrame:
    if before.empty:
        return after
    old = before.reindex(index=after.index, columns=after.columns)
    same = np.isclose(old.to_numpy(), after.to_numpy(), equal_nan=True).all(axis=1)
    same &= after.index.isin(before.index)
    return after.loc[~same]


def run_ingestion(store: Store, start: pd.Timestamp | None = None,
                  end: pd.Timestamp | None = None, run_id: str | None = None) -> dict:
    run_id = run_id or new_id("ingest-")
    end = end or utcnow().floor("h")
    stored = store.read("raw_observations")
    existing = from_table(stored) if len(stored) else pd.DataFrame(columns=RAW_COLUMNS)

    if start is None:
        start = end - pd.Timedelta(hours=config.INGEST_LOOKBACK_HOURS)
        if len(existing):
            # Self-healing: if runs were missed for longer than the look-back, cover the gap.
            start = min(start, existing.index.max() - pd.Timedelta(hours=3))
        else:
            raise RuntimeError("The feature store is empty. Run `python -m weathercast backfill` first.")

    sources, failures = collect(start, end)
    store.upsert("failure_log", pd.DataFrame(
        [failure_row(run_id, name, error) for name, error in failures]))
    fresh = combine_sources(sources)
    if fresh.empty:
        store.flush()
        raise RuntimeError(f"No data source returned data. Failures: {failures}")

    merged = merge_raw(existing if len(existing) else None, fresh)
    changed = _changed_rows(existing, merged)
    feature_rows = pd.DataFrame()
    if len(changed):
        store.upsert("raw_observations", to_table(changed))
        features = build_features(merged)
        # A new observation also completes the target of the row 24h earlier.
        first = changed.index.min() - pd.Timedelta(hours=config.HORIZON)
        feature_rows = features.loc[features.index >= first]
        if len(feature_rows):
            store.upsert("hourly_features", to_table(feature_rows))
    store.flush()

    summary = {
        "run_id": run_id,
        "sources": sorted(sources),
        "failed_sources": [name for name, _ in failures],
        "raw_rows_changed": int(len(changed)),
        "feature_rows_written": int(len(feature_rows)),
        "latest_observation": str(merged.index.max()),
    }
    log.info("Ingestion finished: %s", summary)
    return summary


def run_backfill(store: Store, days: int = config.BACKFILL_DAYS) -> dict:
    end = utcnow().floor("h")
    return run_ingestion(store, start=(end - pd.Timedelta(days=days)).normalize(), end=end,
                         run_id=new_id("backfill-"))


def load_features(store: Store) -> pd.DataFrame:
    """Feature table on a gap-free hourly index (missing hours become NaN rows)."""
    rows = store.read("hourly_features")
    if rows.empty:
        return pd.DataFrame()
    frame = from_table(rows)
    return frame.reindex(pd.date_range(frame.index.min(), frame.index.max(), freq="h"))
