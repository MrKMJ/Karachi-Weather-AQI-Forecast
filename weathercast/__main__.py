"""Command line entry point: ``python -m weathercast <command>``."""

from __future__ import annotations

import argparse
import json
import logging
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
    commands.add_parser("eda", help="write EDA figures and summary to docs/")
    commands.add_parser("evaluate-agents", help="back-test alerts and drift for the report")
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
        # Fail the job (so it is visible in CI) when a stage broke.
        return 1 if ingestion_error or result["agents"]["failed_agents"] else 0
    elif args.command == "eda":
        from .eda import run_eda

        result = run_eda(store)
    else:
        from .evaluate import evaluate_agents

        result = evaluate_agents(store)
    print(json.dumps(result, indent=2, default=str))
    return 0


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
