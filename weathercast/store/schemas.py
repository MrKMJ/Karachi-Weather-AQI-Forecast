"""Table (feature group) definitions shared by every storage backend.

A feature store fixes a schema when a feature group is created, so every write
goes through :func:`conform` to get exactly these columns and types.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from ..features import all_columns
from ..fusion import RAW_COLUMNS

MAX_TEXT = 8000


@dataclass(frozen=True)
class Table:
    name: str
    key: str
    columns: dict  # column -> "str" | "float" | "int" | "time"
    description: str


def _table(name, key, description, **columns) -> Table:
    return Table(name, key, {key: columns.pop(key, "str"), "event_time": "time"} | columns, description)


TABLES = {
    t.name: t
    for t in [
        _table("raw_observations", "ts", "Per-source hourly observations", ts="int",
               **{c: "float" for c in RAW_COLUMNS}),
        _table("hourly_features", "ts", "Engineered features and 24h-ahead targets", ts="int",
               **{c: "float" for c in all_columns()}),
        _table("forecast_ledger", "id", "Every forecast issued by the Forecast Agent",
               run_id="str", origin_time="time", target_time="time", horizon="int", metric="str",
               forecast="float", naive="float", model_family="str", model_version="str"),
        _table("alerts", "id", "Hazard alerts for the public and the team",
               run_id="str", hazard="str", metric="str", level="str", severity="int", status="str",
               valid_from="time", valid_to="time", peak_value="float", threshold="float",
               msg_public="str", msg_sensitive="str", msg_outdoor="str", source="str"),
        _table("weather_reports", "id", "News-style weather reports",
               run_id="str", headline="str", body="str", source="str", reason="str"),
        _table("agent_decisions", "id", "Every decision taken by an agent",
               run_id="str", agent="str", decision="str", details="str"),
        _table("llm_calls", "id", "Prompt, response, latency and status of every LLM call",
               run_id="str", agent="str", model="str", status="str", latency_ms="float",
               prompt="str", response="str", error="str"),
        _table("failure_log", "id", "Failed LLM calls, data sources and pipeline steps",
               run_id="str", component="str", error="str"),
        _table("drift_log", "id", "Data and model drift events",
               run_id="str", metric="str", drift_type="str", score="float", threshold="float",
               action="str", details="str"),
        _table("ledger_state", "id", "Shared agent state carried between graph runs",
               state_json="str"),
        _table("training_runs", "id", "Validation scores of every model in every training run",
               run_id="str", reason="str", metric="str", family="str", rmse="float", mae="float",
               r2="float", direction_mae="float", is_champion="int", replaced="int",
               model_version="str", n_train="int", n_val="int", val_start="time", val_end="time"),
        _table("explanations", "id", "Mean absolute SHAP value per feature",
               run_id="str", metric="str", family="str", method="str", is_champion="int",
               feature="str", importance="float", direction="float"),
        _table("shap_samples", "id", "Per-sample SHAP values for the top features",
               run_id="str", metric="str", family="str", feature="str", sample="int",
               shap_value="float", feature_value="float"),
    ]
}


def conform(frame: pd.DataFrame, table: str) -> pd.DataFrame:
    spec = TABLES[table]
    frame = frame.reset_index(drop=True)
    out = {}
    for column, kind in spec.columns.items():
        series = frame[column] if column in frame else pd.Series([None] * len(frame), dtype="object")
        if kind == "float":
            out[column] = pd.to_numeric(series, errors="coerce").astype("float64")
        elif kind == "int":
            out[column] = pd.to_numeric(series, errors="coerce").fillna(0).astype("int64")
        elif kind == "time":
            out[column] = pd.to_datetime(series, utc=True).astype("datetime64[us, UTC]")
        else:
            out[column] = series.fillna("").astype(str).str.slice(0, MAX_TEXT).astype("object")
    return pd.DataFrame(out)
