"""Daily / on-demand training with champion-challenger replacement.

Time-based split: the newest ``VALIDATION_DAYS`` of labelled rows validate, and
training stops 24 hours before them so no training target falls inside the
validation period.

The registered champion of each target is re-scored on the *same* validation
window as the new candidates and is replaced only if a candidate has a lower
RMSE. Comparing a fresh score with a stored one would compare different weather.
"""

from __future__ import annotations

import logging
import time

import numpy as np
import pandas as pd

from . import config
from .drift_stats import calibrate_thresholds
from .features import feature_columns, target_columns
from .fusion import wind_direction
from .ingest import load_features
from .metrics import circular_mae, regression_scores
from .models.common import naive_forecast
from .registry import load_bundle, predict_champion, save_bundle
from .store import Store
from .utils import new_id, utcnow

log = logging.getLogger(__name__)

MIN_TRAIN_ROWS = 24 * 90


def default_families() -> list:
    from .models.classical import RandomForestForecaster, RidgeForecaster
    from .models.lstm import LSTMForecaster
    from .models.statistical import SarimaxForecaster

    return [SarimaxForecaster(), RidgeForecaster(), RandomForestForecaster(), LSTMForecaster()]


def split(frame: pd.DataFrame, validation_days: int) -> tuple[pd.DatetimeIndex, pd.DatetimeIndex]:
    complete = frame[feature_columns()].notna().all(axis=1)
    labelled = frame.index[complete & frame[target_columns()].notna().all(axis=1)]
    if labelled.empty:
        raise RuntimeError("No labelled rows in the feature store")
    val_start = labelled.max() - pd.Timedelta(days=validation_days)
    val = labelled[labelled > val_start]
    train = labelled[labelled <= val_start - pd.Timedelta(hours=config.HORIZON)]
    if len(train) < MIN_TRAIN_ROWS:
        raise RuntimeError(f"Only {len(train)} training rows; at least {MIN_TRAIN_ROWS} are needed. "
                           "Back-fill more history.")
    return train, val


def _actual(frame, origins, target) -> np.ndarray:
    return frame.loc[origins, f"target_{target}"].to_numpy()


def _direction_error(frame, origins, predictions: dict) -> float:
    actual = wind_direction(_actual(frame, origins, "wind_u"), _actual(frame, origins, "wind_v"))
    predicted = wind_direction(predictions["wind_u"], predictions["wind_v"])
    # Direction is meaningless in near-calm air, so score hours with >= 1 m/s.
    windy = _actual(frame, origins, "wind_speed") >= 1.0
    return circular_mae(actual[windy], predicted[windy])


def run_training(store: Store, reason: str = "scheduled", families: list | None = None,
                 validation_days: int = config.VALIDATION_DAYS, with_shap: bool = True) -> dict:
    run_id = new_id("train-")
    now = utcnow()
    frame = load_features(store)
    if frame.empty:
        raise RuntimeError("The feature store is empty. Run `python -m weathercast backfill` first.")
    train, val = split(frame, validation_days)
    log.info("Training on %d rows (%s to %s), validating on %d rows (%s to %s)",
             len(train), train.min(), train.max(), len(val), val.min(), val.max())

    candidates = {}
    failures = []
    for model in families or default_families():
        started = time.time()
        try:
            model.fit(frame, train, config.TARGETS)
            candidates[model.family] = model
            log.info("Fitted %s in %.0fs", model.family, time.time() - started)
        except Exception as exc:  # noqa: BLE001 - other families can still compete
            log.exception("Training %s failed", model.family)
            failures.append({"id": new_id("fail-"), "event_time": utcnow(), "run_id": run_id,
                             "component": f"train.{model.family}", "error": str(exc)})
    store.upsert("failure_log", pd.DataFrame(failures))
    if not candidates:
        store.flush()
        raise RuntimeError("Every model family failed to train")

    predictions: dict[str, dict] = {"naive": {
        t: naive_forecast(frame, val, t) for t in config.TARGETS}}
    for family, model in candidates.items():
        predictions[family] = {t: model.predict(frame, val, t) for t in config.TARGETS}

    current, current_version = load_bundle(store)
    incumbent: dict[str, np.ndarray] = {}
    if current is not None:
        for target in config.TARGETS:
            try:
                incumbent[target] = predict_champion(current, frame, val, target)
            except Exception as exc:  # noqa: BLE001 - e.g. the feature set changed
                log.warning("Current champion for %s cannot be scored: %s", target, exc)

    scores = {family: {t: regression_scores(_actual(frame, val, t), p[t]) for t in config.TARGETS}
              for family, p in predictions.items()}

    champions, models, replaced = {}, {}, {}
    for target in config.TARGETS:
        best = min(candidates, key=lambda f: scores[f][target]["rmse"])
        chosen_score, chosen_family = scores[best][target], best
        model_id = f"{best}@{run_id}"
        replaced[target] = True
        if target in incumbent:
            old_score = regression_scores(_actual(frame, val, target), incumbent[target])
            if not chosen_score["rmse"] < old_score["rmse"]:
                old = current["champions"][target]
                chosen_score, chosen_family = old_score, old["family"]
                model_id, replaced[target] = old["model_id"], False
        models[model_id] = (candidates[best] if replaced[target] else current["models"][model_id])
        naive = scores["naive"][target]
        champions[target] = {
            "model_id": model_id, "family": chosen_family, "rmse": chosen_score["rmse"],
            "mae": chosen_score["mae"], "r2": chosen_score["r2"], "naive_rmse": naive["rmse"],
            "naive_mae": naive["mae"], "naive_r2": naive["r2"],
            "val_start": val.min(), "val_end": val.max(),
        }

    champion_predictions = {
        t: (predictions[champions[t]["family"]][t] if replaced[t] else incumbent[t])
        for t in ("wind_u", "wind_v")}

    explanations = samples = pd.DataFrame()
    if with_shap:
        from .explain import explain

        # Must run before pruning: it also explains non-champion forest targets.
        explanations, samples = explain(
            {"champions": champions, "models": models}, candidates, frame, train, val, run_id, now)

    version = current_version
    if any(replaced.values()):
        for model_id, model in models.items():
            model.keep_only([t for t, c in champions.items() if c["model_id"] == model_id])
        reference = frame.loc[train, config.DRIFT_VARIABLES]
        version = save_bundle(store, {
            "run_id": run_id, "created_at": now, "champions": champions, "models": models,
            "drift_reference": reference, "drift_thresholds": calibrate_thresholds(reference),
            "train_start": train.min(), "train_end": train.max(),
        })
        log.info("Registered model version %s", version)
    else:
        log.info("No candidate beat the current champions; version %s stays", current_version)

    rows = []

    def row(target, family, score, *, champion=False, was_replaced=False, direction=np.nan):
        rows.append({
            "id": f"{run_id}|{target}|{family}", "event_time": now, "run_id": run_id,
            "reason": reason, "metric": target, "family": family, "rmse": score["rmse"],
            "mae": score["mae"], "r2": score["r2"], "direction_mae": direction,
            "is_champion": int(champion), "replaced": int(was_replaced),
            "model_version": f"v{version}", "n_train": len(train), "n_val": score["n"],
            "val_start": val.min(), "val_end": val.max()})

    for family in predictions:
        direction = _direction_error(frame, val, predictions[family])
        for target in config.TARGETS:
            is_champion = replaced[target] and champions[target]["family"] == family
            row(target, family, scores[family][target], champion=is_champion,
                was_replaced=is_champion and current is not None,
                direction=direction if target.startswith("wind_") else np.nan)
    champion_direction = _direction_error(frame, val, champion_predictions)
    for target, values in incumbent.items():
        row(target, f"incumbent_{current['champions'][target]['family']}",
            regression_scores(_actual(frame, val, target), values),
            champion=not replaced[target],
            direction=champion_direction if target.startswith("wind_") else np.nan)
    store.upsert("training_runs", pd.DataFrame(rows))
    store.upsert("explanations", explanations)
    store.upsert("shap_samples", samples)
    store.flush()

    return {
        "run_id": run_id, "reason": reason, "model_version": version,
        "replaced": [t for t, r in replaced.items() if r],
        "champions": {t: {"family": c["family"], "rmse": round(c["rmse"], 4),
                          "naive_rmse": round(c["naive_rmse"], 4)}
                      for t, c in champions.items()},
        "wind_direction_mae_deg": round(champion_direction, 1),
    }
