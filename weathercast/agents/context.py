"""Objects shared by the agent nodes during one graph run."""

from __future__ import annotations

import json
import operator
from dataclasses import dataclass, field
from typing import Annotated, TypedDict

import pandas as pd

from .. import config
from ..ingest import from_table, load_features
from ..store import Store
from ..utils import new_id, redact, utcnow
from .llm import LLMClient

STATE_ID = "agent_state"


class GraphState(TypedDict, total=False):
    """State passed between the nodes. ``memory`` survives between runs."""

    mode: str
    memory: dict
    forecast: pd.DataFrame  # indexed by target time, one column per metric
    alerts: list            # hazards present in this forecast
    new_alerts: list        # the subset that is new or has escalated
    report: dict
    drift_events: list
    errors: Annotated[list, operator.add]


@dataclass
class Context:
    store: Store
    run_id: str
    llm: LLMClient
    bundle: dict | None = None
    model_version: int | None = None
    now: pd.Timestamp = field(default_factory=utcnow)
    decisions: list = field(default_factory=list)
    failures: list = field(default_factory=list)
    _features: pd.DataFrame | None = None
    _raw: pd.DataFrame | None = None

    def features(self) -> pd.DataFrame:
        if self._features is None:
            self._features = load_features(self.store)
        return self._features

    def raw(self) -> pd.DataFrame:
        if self._raw is None:
            rows = self.store.read("raw_observations")
            self._raw = from_table(rows) if len(rows) else pd.DataFrame()
        return self._raw

    def decide(self, agent: str, decision: str, **details) -> None:
        """Log one agent decision."""
        self.decisions.append({
            "id": new_id("dec-"), "event_time": utcnow(), "run_id": self.run_id, "agent": agent,
            "decision": decision, "details": json.dumps(details, default=str)})

    def fail(self, component: str, error: object) -> None:
        self.failures.append({
            "id": new_id("fail-"), "event_time": utcnow(), "run_id": self.run_id,
            "component": component, "error": redact(error)})


def load_memory(store: Store) -> dict:
    rows = store.read("ledger_state")
    rows = rows[rows["id"] == STATE_ID]
    if rows.empty:
        return {}
    return json.loads(rows.iloc[-1]["state_json"] or "{}")


def save_memory(store: Store, memory: dict) -> None:
    store.upsert("ledger_state", pd.DataFrame([{
        "id": STATE_ID, "event_time": utcnow(), "state_json": json.dumps(memory, default=str)}]))


def local_time(stamp) -> str:
    """Human-readable local time, for example ``Fri 3 PM``."""
    local = pd.Timestamp(stamp).tz_convert(config.TIMEZONE)
    hour = local.hour % 12 or 12
    return f"{local:%a} {hour} {'AM' if local.hour < 12 else 'PM'}"
