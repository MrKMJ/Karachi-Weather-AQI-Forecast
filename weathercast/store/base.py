"""Storage interface: buffered upserts plus a model registry."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import pandas as pd

from .schemas import TABLES, conform


def merge(table: str, old: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    """Upsert ``new`` into ``old`` on the table's primary key."""
    key = TABLES[table].key
    frames = [f for f in (old, new) if f is not None and len(f)]
    if not frames:
        return conform(pd.DataFrame(), table)
    combined = pd.concat(frames, ignore_index=True)
    combined = combined.drop_duplicates(subset=key, keep="last")
    return combined.sort_values(["event_time", key], kind="stable").reset_index(drop=True)


class Store(ABC):
    """Writes are buffered until :meth:`flush`; reads always see buffered rows."""

    name = "base"

    def __init__(self) -> None:
        self._cache: dict[str, pd.DataFrame] = {}
        self._pending: dict[str, pd.DataFrame] = {}

    # -- tables ----------------------------------------------------------------
    @abstractmethod
    def _read(self, table: str) -> pd.DataFrame: ...

    @abstractmethod
    def _write(self, table: str, rows: pd.DataFrame) -> None: ...

    def read(self, table: str, *, fresh: bool = False) -> pd.DataFrame:
        """``fresh`` re-reads from the backend (for long-lived processes)."""
        if fresh or table not in self._cache:
            stored = self._read(table)
            stored = conform(stored, table) if len(stored) else conform(pd.DataFrame(), table)
            self._cache[table] = merge(table, stored, self._pending.get(table))
        return self._cache[table].copy()

    def upsert(self, table: str, frame: pd.DataFrame) -> None:
        if frame is None or frame.empty:
            return
        rows = conform(frame, table)
        self._pending[table] = merge(table, self._pending.get(table), rows)
        if table in self._cache:
            self._cache[table] = merge(table, self._cache[table], rows)

    def flush(self) -> None:
        """Write buffered rows. A failing table does not block the others."""
        errors = []
        for table in list(self._pending):
            try:
                self._write(table, self._pending[table])
                del self._pending[table]
            except Exception as exc:  # noqa: BLE001 - reported together below
                errors.append(f"{table}: {exc}")
        if errors:
            raise RuntimeError("Failed to write to the feature store: " + "; ".join(errors))

    # -- model registry ----------------------------------------------------------
    @abstractmethod
    def save_model(self, directory: Path, metrics: dict, description: str) -> int:
        """Register the files in ``directory`` as a new model version."""

    @abstractmethod
    def load_model(self, destination: Path) -> tuple[Path, int] | None:
        """Fetch the newest model version, or None when nothing is registered."""
