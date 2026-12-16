"""Hopsworks Feature Store and Model Registry backend."""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path

import pandas as pd

from .. import config
from .base import Store
from .schemas import TABLES

log = logging.getLogger(__name__)

FEATURE_GROUP_VERSION = 1
PREFIX = "weathercast_"
# A later step in the same workflow reads these back (back-fill -> train).
# The same applies to the agent tables: on the free Hopsworks tier, materialisation jobs
# launched at the same time sometimes fail (seen for agent_decisions, ledger_state and
# llm_calls), so every write waits for its job and the jobs run one after another.
WAIT_FOR = set(TABLES)
WRITE_ATTEMPTS = 3  # a failed materialisation job is retried (see _write)
RETRY_PAUSE_S = 30
# Messages that mean "this feature group has no materialised data yet".
EMPTY_MARKERS = ("no data", "hasn't been materialized", "has not been materialized",
                 "no hudi", "not a hudi table", "path does not exist", "no commits")


class HopsworksStore(Store):
    name = "hopsworks"

    def __init__(self) -> None:
        super().__init__()
        try:
            import hopsworks
        except ImportError as exc:
            raise RuntimeError(
                'The Hopsworks client is not installed: pip install "hopsworks[python]"') from exc
        # GitHub Actions sets an unset variable to "", and the client treats a present-but-empty
        # HOPSWORKS_HOST as a real host instead of falling back to Hopsworks SaaS.
        if not os.environ.get("HOPSWORKS_HOST", "").strip():
            os.environ.pop("HOPSWORKS_HOST", None)
        self.project = hopsworks.login(
            host=config.HOPSWORKS_HOST or None,
            project=config.HOPSWORKS_PROJECT or None,
            api_key_value=config.HOPSWORKS_API_KEY,
            engine="python",
        )
        self.features = self.project.get_feature_store()
        self._registry = None

    # -- feature groups ------------------------------------------------------------
    def _read(self, table: str) -> pd.DataFrame:
        group = self.features.get_feature_group(PREFIX + table, version=FEATURE_GROUP_VERSION)
        if group is None:
            return pd.DataFrame()
        try:
            return group.read()
        except Exception as exc:  # noqa: BLE001
            # Only an empty group may be treated as empty: swallowing other errors
            # would make the pipeline believe its history had vanished.
            if any(marker in str(exc).lower() for marker in EMPTY_MARKERS):
                log.info("Feature group %s has no data yet", table)
                return pd.DataFrame()
            raise

    def _write(self, table: str, rows: pd.DataFrame) -> None:
        spec = TABLES[table]
        group = self.features.get_or_create_feature_group(
            name=PREFIX + table,
            version=FEATURE_GROUP_VERSION,
            description=spec.description,
            primary_key=[spec.key],
            event_time="event_time",
            online_enabled=False,
            # Delta needs a library that is not published for Windows; Hudi
            # supports upserts from every platform through a materialisation job.
            time_travel_format="HUDI",
            stream=True,
            statistics_config=False,
        )
        for attempt in range(1, WRITE_ATTEMPTS + 1):
            try:
                group.insert(rows, write_options={"wait_for_job": table in WAIT_FOR})
                return
            except Exception as exc:  # noqa: BLE001 - only a failed materialisation job is retried
                # Seen live: the Hudi job sometimes dies in its metadata table (an index-out-of-
                # bounds error in the column statistics) and a new job on the same rows succeeds.
                if "Job failed" not in str(exc) or attempt == WRITE_ATTEMPTS:
                    raise
                log.warning("Materialisation job for %s failed (attempt %d of %d); retrying: %s",
                            table, attempt, WRITE_ATTEMPTS, exc)
                time.sleep(RETRY_PAUSE_S)

    # -- model registry --------------------------------------------------------------
    @property
    def registry(self):
        if self._registry is None:
            self._registry = self.project.get_model_registry()
        return self._registry

    def save_model(self, directory: Path, metrics: dict, description: str) -> int:
        model = self.registry.python.create_model(
            name=config.MODEL_NAME, metrics=metrics, description=description)
        model.save(str(directory))
        return int(model.version)

    def load_model(self, destination: Path) -> tuple[Path, int] | None:
        models = self.registry.get_models(config.MODEL_NAME)
        if not models:
            return None
        newest = max(models, key=lambda m: int(m.version))
        path = newest.download(local_path=str(destination))
        return Path(path), int(newest.version)
