"""Parquet files on disk. Used when no Hopsworks API key is configured."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import pandas as pd

from .base import Store, merge
from .schemas import conform


class LocalStore(Store):
    name = "local"

    def __init__(self, root: Path) -> None:
        super().__init__()
        self.tables = Path(root) / "store"
        self.registry = Path(root) / "registry"

    def _read(self, table: str) -> pd.DataFrame:
        path = self.tables / f"{table}.parquet"
        return pd.read_parquet(path) if path.exists() else pd.DataFrame()

    def _write(self, table: str, rows: pd.DataFrame) -> None:
        self.tables.mkdir(parents=True, exist_ok=True)
        existing = self._read(table)
        if len(existing):
            existing = conform(existing, table)
        path = self.tables / f"{table}.parquet"
        temporary = path.with_suffix(".tmp")
        merge(table, existing, rows).to_parquet(temporary, index=False)
        os.replace(temporary, path)  # readers never see a half-written file

    def _versions(self) -> list[int]:
        if not self.registry.exists():
            return []
        return sorted(int(p.name[1:]) for p in self.registry.glob("v*")
                      if p.name[1:].isdigit() and (p / "metrics.json").exists())

    def save_model(self, directory: Path, metrics: dict, description: str) -> int:
        version = (self._versions() or [0])[-1] + 1
        target = self.registry / f"v{version}"
        shutil.copytree(directory, target, dirs_exist_ok=True)
        # Written last: a version only counts once its metrics file exists.
        (target / "metrics.json").write_text(
            json.dumps({"metrics": metrics, "description": description}, indent=2))
        return version

    def load_model(self, destination: Path) -> tuple[Path, int] | None:
        versions = self._versions()
        if not versions:
            return None
        return self.registry / f"v{versions[-1]}", versions[-1]
