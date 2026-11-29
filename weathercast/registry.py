"""Champion bundle: one registered model version holding the best model per target."""

from __future__ import annotations

import tempfile
from pathlib import Path

import joblib
import numpy as np

from .store import Store

BUNDLE_FILE = "bundle.joblib"


def load_bundle(store: Store) -> tuple[dict, int] | tuple[None, None]:
    with tempfile.TemporaryDirectory() as temporary:
        found = store.load_model(Path(temporary))
        if found is None:
            return None, None
        directory, version = found
        return joblib.load(Path(directory) / BUNDLE_FILE), version


def save_bundle(store: Store, bundle: dict) -> int:
    metrics = {}
    for target, champion in bundle["champions"].items():
        for name in ("rmse", "mae", "r2"):
            value = champion.get(name)
            if value is not None and np.isfinite(value):
                metrics[f"{target}_{name}"] = float(value)
    families = ", ".join(f"{t}={c['family']}" for t, c in bundle["champions"].items())
    with tempfile.TemporaryDirectory() as temporary:
        joblib.dump(bundle, Path(temporary) / BUNDLE_FILE, compress=3)
        return store.save_model(Path(temporary), metrics, f"Champions: {families}"[:500])


def predict_champion(bundle: dict, frame, origins, target: str) -> np.ndarray:
    champion = bundle["champions"][target]
    return bundle["models"][champion["model_id"]].predict(frame, origins, target)
