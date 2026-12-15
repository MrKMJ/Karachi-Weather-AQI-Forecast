"""Every model family can be explained, and the report generators run."""

import pandas as pd
import pytest

from weathercast import config
from weathercast.evaluate import evaluate_agents
from weathercast.explain import shap_values
from weathercast.ingest import load_features
from weathercast.models.classical import RandomForestForecaster, RidgeForecaster
from weathercast.models.lstm import LSTMForecaster
from weathercast.models.statistical import SarimaxForecaster
from weathercast.registry import load_bundle
from weathercast.train import run_training, split

TARGET = "temperature"


@pytest.mark.parametrize("model", [
    RidgeForecaster(), RandomForestForecaster(n_estimators=10), SarimaxForecaster(fit_hours=24 * 20),
    LSTMForecaster(hidden=8, max_epochs=1),
], ids=lambda m: m.family)
def test_every_family_is_explainable(store, model):
    frame = load_features(store)
    train, val = split(frame, 20)
    model.fit(frame, train, [TARGET])
    origins = val[:12]
    method, values, x = shap_values(model, frame, train, origins, TARGET)
    assert "SHAP" in method
    assert values.shape == x.shape == (12, x.shape[1])
    assert abs(values).sum() > 0


def test_agent_evaluation_report(store, tmp_path, monkeypatch):
    run_training(store, families=[RidgeForecaster()], validation_days=20, with_shap=False)
    monkeypatch.setattr(config, "ROOT", tmp_path)
    result = evaluate_agents(store)
    assert result["alert_days"] > 10
    text = (tmp_path / "docs" / "AGENT_EVALUATION.md").read_text(encoding="utf-8")
    assert "## Alert quality" in text and "injected shifts" in text
    assert load_bundle(store)[1] == 1
    assert isinstance(pd.Timestamp(load_bundle(store)[0]["train_end"]), pd.Timestamp)


def test_training_report_lists_champions_and_features(store):
    from weathercast.training_report import training_report

    run_training(store, families=[RidgeForecaster()], validation_days=20, with_shap=True)
    text = training_report(store)
    assert "Validation RMSE" in text and "| temperature |" in text
    assert "**" in text  # a champion is marked
    assert "Strongest features" in text
