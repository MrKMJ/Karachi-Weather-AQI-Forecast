"""The LangGraph graph connecting the four agents.

    load_memory -> forecast -> alert -> drift --(report due?)--> report -> persist
                                          \\---------------------------------^

Each run restores shared state from the Forecast Ledger, and ``persist`` writes
it back together with every decision, LLM call and failure.
"""

from __future__ import annotations

import logging

import pandas as pd
from langgraph.graph import END, START, StateGraph

from ..registry import load_bundle
from ..store import Store
from ..utils import new_id
from .alert import alert_node
from .context import Context, GraphState, load_memory, save_memory
from .drift import drift_node
from .forecast import forecast_node
from .llm import LLMClient
from .report import report_node, report_reason

log = logging.getLogger(__name__)


def build_graph(ctx: Context):
    def guarded(name, node):
        """A failing agent is logged and the rest of the graph still runs."""
        def run(state: GraphState) -> dict:
            try:
                return node(ctx, state)
            except Exception as exc:  # noqa: BLE001
                log.exception("%s agent failed", name)
                ctx.fail(f"agent.{name}", f"{type(exc).__name__}: {exc}")
                ctx.decide(name, "failed", error=type(exc).__name__)
                return {"errors": [name]}
        return run

    def restore(state: GraphState) -> dict:
        return {"memory": load_memory(ctx.store)}

    def persist(state: GraphState) -> dict:
        save_memory(ctx.store, state.get("memory", {}))
        ctx.store.upsert("agent_decisions", pd.DataFrame(ctx.decisions))
        ctx.store.upsert("llm_calls", pd.DataFrame(ctx.llm.calls))
        ctx.store.upsert("failure_log", pd.DataFrame(ctx.failures + ctx.llm.failures))
        ctx.store.flush()
        return {}

    def route_report(state: GraphState) -> str:
        reason = report_reason(ctx, state)
        if not reason:
            ctx.decide("report", "skipped: no forecast" if state.get("forecast") is None else
                       "no report needed: already published today and no new alert")
            return "persist"
        return "report"

    graph = StateGraph(GraphState)
    graph.add_node("load_memory", restore)
    graph.add_node("forecast_agent", guarded("forecast", forecast_node))
    graph.add_node("alert_agent", guarded("alert", alert_node))
    graph.add_node("drift_agent", guarded("drift", drift_node))
    graph.add_node("report_agent", guarded("report", report_node))
    graph.add_node("persist", persist)
    graph.add_edge(START, "load_memory")
    graph.add_edge("load_memory", "forecast_agent")
    graph.add_edge("forecast_agent", "alert_agent")
    graph.add_edge("alert_agent", "drift_agent")
    graph.add_conditional_edges("drift_agent", route_report,
                                {"report": "report_agent", "persist": "persist"})
    graph.add_edge("report_agent", "persist")
    graph.add_edge("persist", END)
    return graph.compile()


def run_agents(store: Store, mode: str = "hourly", llm: LLMClient | None = None,
               now: pd.Timestamp | None = None) -> dict:
    run_id = new_id("agents-")
    ctx = Context(store=store, run_id=run_id, llm=llm or LLMClient(run_id))
    if now is not None:
        ctx.now = now
    try:
        ctx.bundle, ctx.model_version = load_bundle(store)
    except Exception as exc:  # noqa: BLE001 - agents still log why they could not run
        ctx.fail("registry", f"{type(exc).__name__}: {exc}")
    final = build_graph(ctx).invoke({"mode": mode, "errors": []})
    return {
        "run_id": run_id,
        "forecast_hours": 0 if final.get("forecast") is None else len(final["forecast"]),
        "alerts": [f"{a['hazard']}: {a['level']} ({a['status']})" for a in final.get("alerts", [])],
        "report": (final.get("report") or {}).get("headline"),
        "drift_events": len(final.get("drift_events") or []),
        "failed_agents": final.get("errors", []),
        "pending_training": final.get("memory", {}).get("pending_training"),
    }
