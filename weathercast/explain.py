"""SHAP explanations for every model family."""

from __future__ import annotations

import logging
import warnings

import numpy as np
import pandas as pd

from . import config

log = logging.getLogger(__name__)

N_SAMPLES = 100
N_BACKGROUND = 100
KEEP_FEATURES = 25
SAMPLE_FEATURES = 12


def _sample(index: pd.DatetimeIndex, size: int, seed: int) -> pd.DatetimeIndex:
    if len(index) <= size:
        return index
    rng = np.random.default_rng(seed)
    return index[np.sort(rng.choice(len(index), size=size, replace=False))]


def shap_values(model, frame: pd.DataFrame, train_origins, origins, target: str):
    """Return ``(method, shap_matrix, feature_matrix)`` for the sampled origins."""
    import shap

    family = model.family
    if family in ("ridge", "random_forest"):
        x = frame.loc[origins, model.columns]
        estimator = model.models[target]
        if family == "random_forest":
            values = shap.TreeExplainer(estimator).shap_values(x, check_additivity=False)
            return "TreeSHAP", np.asarray(values), x
        scaler, ridge = estimator[0], estimator[1]
        background = scaler.transform(frame.loc[_sample(train_origins, N_BACKGROUND, 1),
                                                model.columns])
        explainer = shap.LinearExplainer(ridge, background)
        return "LinearSHAP", np.asarray(explainer.shap_values(scaler.transform(x))), x

    if family == "lstm":
        import torch

        background = torch.from_numpy(
            model._windows(frame, _sample(train_origins, N_BACKGROUND, 1)))
        inputs = torch.from_numpy(model._windows(frame, origins))
        column = model.targets.index(target)

        class OneOutput(torch.nn.Module):
            def __init__(self, network):
                super().__init__()
                self.network = network

            def forward(self, value):
                return self.network(value)[:, column:column + 1]

        wrapper = OneOutput(model.network).eval()
        explainer = shap.GradientExplainer(wrapper, background)
        values = explainer.shap_values(inputs, nsamples=100, rseed=0)
        values = np.asarray(values[0] if isinstance(values, list) else values)
        if values.ndim == 4:
            values = values[..., 0]
        from .models.lstm import INPUTS

        # Attribute across the 48 time steps, then express in the target's units.
        per_feature = values.sum(axis=1) * model.y_std[column]
        return "GradientSHAP", per_feature, frame.loc[origins, INPUTS]

    if family == "sarimax":
        regressors, beta, memory, scale = model.components(frame, origins, target)
        base = model.components(frame, _sample(train_origins[-720:], N_BACKGROUND, 1), target)
        # The model is additive, so these are exact SHAP values of the predicted change.
        values = (regressors.to_numpy() - base[0].to_numpy().mean(axis=0)) * beta * scale
        error_term = (memory - base[2].mean()) * scale
        x = pd.DataFrame(regressors.to_numpy() * scale, columns=regressors.columns, index=origins)
        x["sarima_error_memory"] = memory * scale
        return "LinearSHAP", np.column_stack([values, error_term]), x

    raise ValueError(f"No explainer for model family {family}")


def explain(bundle: dict, candidates: dict, frame: pd.DataFrame, train_origins, val_origins,
            run_id: str, now: pd.Timestamp) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Explain each champion, plus this run's Random Forest for a common reference."""
    summary, samples = [], []
    origins = _sample(val_origins, N_SAMPLES, 0)
    for target, champion in bundle["champions"].items():
        jobs = [(bundle["models"][champion["model_id"]], True)]
        forest = candidates.get("random_forest")
        if champion["family"] != "random_forest" and forest is not None:
            jobs.append((forest, False))
        for model, is_champion in jobs:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    method, values, x = shap_values(model, frame, train_origins, origins, target)
            except Exception as exc:  # noqa: BLE001 - explanations never fail a training run
                log.warning("SHAP failed for %s/%s: %s", target, model.family, exc)
                continue
            importance = np.abs(values).mean(axis=0)
            order = np.argsort(importance)[::-1][:KEEP_FEATURES]
            for rank, j in enumerate(order):
                column = x.columns[j]
                feature = x.iloc[:, j].to_numpy(dtype="float64")
                if np.std(feature) > 0 and np.std(values[:, j]) > 0:
                    direction = float(np.corrcoef(feature, values[:, j])[0, 1])
                else:
                    direction = 0.0
                summary.append({
                    "id": f"{target}|{model.family}|{column}", "event_time": now,
                    "run_id": run_id, "metric": target, "family": model.family, "method": method,
                    "is_champion": int(is_champion), "feature": column,
                    "importance": float(importance[j]), "direction": direction})
                if is_champion and rank < SAMPLE_FEATURES:
                    samples.extend({
                        "id": f"{target}|{column}|{i}", "event_time": now, "run_id": run_id,
                        "metric": target, "family": model.family, "feature": column, "sample": i,
                        "shap_value": float(values[i, j]), "feature_value": float(feature[i])}
                        for i in range(len(x)))
    return pd.DataFrame(summary), pd.DataFrame(samples)
