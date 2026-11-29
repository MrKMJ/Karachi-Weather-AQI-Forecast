"""Pick the storage backend: Hopsworks when configured, local parquet otherwise."""

from __future__ import annotations

from .. import config
from .base import Store
from .schemas import TABLES, conform

__all__ = ["Store", "TABLES", "conform", "get_store"]


def get_store(backend: str | None = None) -> Store:
    backend = backend or config.STORE_BACKEND
    if backend == "auto":
        backend = "hopsworks" if config.HOPSWORKS_API_KEY else "local"
    if backend == "hopsworks":
        from .hopsworks_store import HopsworksStore

        return HopsworksStore()
    if backend == "local":
        from .local import LocalStore

        return LocalStore(config.DATA_DIR)
    raise ValueError(f"Unknown STORE_BACKEND '{backend}' (use auto, hopsworks or local)")
