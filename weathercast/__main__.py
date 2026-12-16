"""Command line entry point: ``python -m weathercast <command>``."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys

from . import config
from .store import get_store


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="weathercast", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    backfill = commands.add_parser("backfill", help="load historical data into the feature store")
    backfill.add_argument("--days", type=int, default=config.BACKFILL_DAYS)
    commands.add_parser("ingest", help="run the feature pipeline for the latest hours")
    train = commands.add_parser("train", help="train, compare and register models")
    train.add_argument("--reason", default="manual")
    train.add_argument("--no-shap", action="store_true")
    for name, text in (("agents", "run the agent graph"),
                       ("hourly", "ingest, then run the agent graph")):
        sub = commands.add_parser(name, help=text)
        sub.add_argument("--mode", choices=["hourly", "daily"], default="hourly")
        sub.add_argument("--train-on-request", action="store_true",
                         help="train immediately if the Drift Agent queues a request (local use)")
    commands.add_parser("store-status", help="print row counts (and Hopsworks job states) per table")
    commands.add_parser("eda", help="write EDA figures and summary to docs/")
    commands.add_parser("evaluate-agents", help="back-test alerts and drift for the report")
    commands.add_parser("training-report", help="print the stored training results as Markdown")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    store = get_store()
    logging.info("Using the %s store for %s", store.name, config.CITY)

    if args.command == "backfill":
        from .ingest import run_backfill

        result = run_backfill(store, args.days)
    elif args.command == "ingest":
        from .ingest import run_ingestion

        result = run_ingestion(store)
    elif args.command == "train":
        from .train import run_training

        result = run_training(store, reason=args.reason, with_shap=not args.no_shap)
    elif args.command in ("agents", "hourly"):
        result = {}
        ingestion_error = None
        if args.command == "hourly":
            from .ingest import run_ingestion

            try:
                result["ingestion"] = run_ingestion(store)
            except Exception as exc:  # noqa: BLE001 - agents still run on stored data
                logging.exception("Ingestion failed")
                ingestion_error = exc
        from .agents.graph import run_agents

        result["agents"] = run_agents(store, mode=args.mode)
        pending = result["agents"]["pending_training"]
        if pending and args.train_on_request:
            result["training"] = _train_queued(store, pending)
        print(json.dumps(result, indent=2, default=str))
        if os.environ.get("GITHUB_ACTIONS"):  # say why in an annotation, readable without the log
            if ingestion_error:
                print(f"::error title=ingestion failed::{_one_line(f'{type(ingestion_error).__name__}: {ingestion_error}')}")
            for agent in result["agents"]["failed_agents"]:
                print(f"::error title=agent failed::{_one_line(str(agent))}")
        # Fail the job (so it is visible in CI) when a stage broke.
        return 1 if ingestion_error or result["agents"]["failed_agents"] else 0
    elif args.command == "store-status":
        result = _store_status(store)
        if os.environ.get("GITHUB_ACTIONS"):
            # GitHub shows at most 10 notices per step, so each group is one multi-line notice.
            def notice(title: str, body: str) -> None:
                escaped = body.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")
                print(f"::notice title={title}::{escaped}")

            notice("store tables", "\n".join(
                f"{table}: rows={entry.get('rows')} last job: "
                f"{(entry.get('jobs') or [entry.get('job_error', 'no job')])[-1]}"
                for table, entry in result.items()))
            logs = [f"[{table}] {entry['failed_log']}" for table, entry in result.items()
                    if entry.get("failed_log")]
            if logs:
                notice("failed job logs", "\n\n".join(line[:1500] for line in logs))
            failures = store.read("failure_log", fresh=True)
            if not failures.empty:
                notice("recent failures", "\n".join(
                    f"{row['event_time']:%m-%d %H:%M} {row['component']}: {' '.join(str(row['error']).split())[:200]}"
                    for _, row in failures.sort_values("event_time").tail(15).iterrows()))
    elif args.command == "eda":
        from .eda import run_eda

        result = run_eda(store)
    elif args.command == "training-report":
        from .training_report import training_report

        text = training_report(store)
        print(text)
        if os.environ.get("GITHUB_ACTIONS"):  # one annotation: readable without the log
            escaped = text.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")
            print(f"::notice title=training-report::{escaped}")
        return 0
    else:
        from .evaluate import evaluate_agents

        result = evaluate_agents(store)
    print(json.dumps(result, indent=2, default=str))
    return 0


def _one_line(text: str, limit: int = 600) -> str:
    """Make text safe for a GitHub workflow command (a single line, escaped)."""
    text = " ".join(text.split())[:limit]
    return text.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")


def _job_log_tail(execution, lines: int = 25) -> str:
    """The end of a failed Hopsworks job's error log (or why it could not be read)."""
    try:
        out_path, err_path = execution.download_logs()
        for path in (err_path, out_path):
            if path and os.path.getsize(path):
                with open(path, encoding="utf-8", errors="replace") as handle:
                    return f"{execution.submission_time}: " + " / ".join(handle.read().splitlines()[-lines:])
        return f"{execution.submission_time}: logs are empty"
    except Exception as exc:  # noqa: BLE001 - diagnostics must never break the status report
        return f"{execution.submission_time}: could not read logs ({type(exc).__name__}: {str(exc)[:150]})"


def _store_status(store) -> dict:
    """Row count per table, plus the latest materialisation runs on Hopsworks."""
    from .store.schemas import TABLES

    report = {}
    for name in TABLES:
        entry = {}
        try:
            rows = store.read(name, fresh=True)
            entry["rows"] = len(rows)
            if len(rows) and "event_time" in rows:
                entry["newest"] = str(rows["event_time"].max())
        except Exception as exc:  # noqa: BLE001 - report every table, whatever its state
            entry["read_error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
        project = getattr(store, "project", None)
        if project is not None:
            try:
                job = project.get_jobs_api().get_job(f"weathercast_{name}_1_offline_fg_materialization")
                runs = sorted(job.get_executions() or [], key=lambda e: e.submission_time or "")
                entry["jobs"] = [f"{r.state}/{r.final_status} at {r.submission_time}" for r in runs[-3:]]
                failed = [r for r in runs if str(r.final_status).upper() == "FAILED"]
                if failed:
                    entry["failed_log"] = _job_log_tail(failed[-1])
            except Exception as exc:  # noqa: BLE001
                entry["job_error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
        report[name] = entry
    return report


def _train_queued(store, reason: str) -> dict:
    from .agents.context import load_memory, save_memory
    from .train import run_training

    result = run_training(store, reason=reason)
    memory = load_memory(store)
    memory.pop("pending_training", None)
    save_memory(store, memory)
    store.flush()
    return result


if __name__ == "__main__":
    sys.exit(main())
