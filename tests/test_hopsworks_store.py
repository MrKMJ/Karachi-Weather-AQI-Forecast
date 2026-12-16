"""The Hopsworks backend, checked against the installed client's real signatures.

``create_autospec`` rejects any method or argument the client does not have. This
is not a substitute for a run against a live project.
"""

from unittest.mock import create_autospec

import pandas as pd
import pytest

pytest.importorskip("hopsworks")

from hsfs.feature_group import FeatureGroup  # noqa: E402
from hsfs.feature_store import FeatureStore  # noqa: E402
from hsml.model_registry import ModelRegistry  # noqa: E402

from weathercast.store.hopsworks_store import HopsworksStore  # noqa: E402


def make_store():
    store = HopsworksStore.__new__(HopsworksStore)
    super(HopsworksStore, store).__init__()
    store.features = create_autospec(FeatureStore, instance=True)
    store._registry = create_autospec(ModelRegistry, instance=True)
    return store


def row(identifier="a"):
    return pd.DataFrame([{"id": identifier, "event_time": pd.Timestamp("2026-01-01", tz="UTC"),
                          "run_id": "r", "component": "c", "error": "e"}])


def test_write_creates_an_upsertable_group():
    store = make_store()
    group = create_autospec(FeatureGroup, instance=True)
    store.features.get_or_create_feature_group.return_value = group
    store.upsert("failure_log", row())
    store.flush()
    arguments = store.features.get_or_create_feature_group.call_args.kwargs
    assert arguments["name"] == "weathercast_failure_log"
    assert arguments["primary_key"] == ["id"] and arguments["time_travel_format"] == "HUDI"
    assert list(group.insert.call_args.args[0]["id"]) == ["a"]


def test_missing_group_reads_as_empty_and_buffered_rows_are_visible():
    store = make_store()
    store.features.get_feature_group.return_value = None
    assert store.read("failure_log").empty
    store.upsert("failure_log", row())
    assert len(store.read("failure_log")) == 1


def test_only_empty_group_errors_are_swallowed():
    store = make_store()
    group = create_autospec(FeatureGroup, instance=True)
    store.features.get_feature_group.return_value = group
    group.read.side_effect = RuntimeError("Query failed: no data is available")
    assert store.read("failure_log").empty
    group.read.side_effect = RuntimeError("connection reset by peer")
    with pytest.raises(RuntimeError):
        store.read("drift_log")


def test_failed_write_is_reported_and_kept_for_retry():
    store = make_store()
    store.features.get_or_create_feature_group.side_effect = RuntimeError("quota")
    store.upsert("failure_log", row())
    with pytest.raises(RuntimeError, match="failure_log"):
        store.flush()
    assert "failure_log" in store._pending


def test_failed_materialisation_job_is_retried(monkeypatch):
    from weathercast.store import hopsworks_store

    monkeypatch.setattr(hopsworks_store.time, "sleep", lambda seconds: None)
    store = make_store()
    group = create_autospec(FeatureGroup, instance=True)
    store.features.get_or_create_feature_group.return_value = group
    group.insert.side_effect = [RuntimeError("The Hopsworks Job failed, use the UI"),
                                RuntimeError("The Hopsworks Job failed, use the UI"), None]
    store.upsert("failure_log", row())
    store.flush()
    assert group.insert.call_count == 3 and not store._pending


def test_materialisation_job_failing_every_time_is_reported(monkeypatch):
    from weathercast.store import hopsworks_store

    monkeypatch.setattr(hopsworks_store.time, "sleep", lambda seconds: None)
    store = make_store()
    group = create_autospec(FeatureGroup, instance=True)
    store.features.get_or_create_feature_group.return_value = group
    group.insert.side_effect = RuntimeError("The Hopsworks Job failed, use the UI")
    store.upsert("failure_log", row())
    with pytest.raises(RuntimeError, match="failure_log"):
        store.flush()
    assert group.insert.call_count == hopsworks_store.WRITE_ATTEMPTS and "failure_log" in store._pending


def test_other_write_errors_are_not_retried(monkeypatch):
    from weathercast.store import hopsworks_store

    monkeypatch.setattr(hopsworks_store.time, "sleep", lambda seconds: None)
    store = make_store()
    group = create_autospec(FeatureGroup, instance=True)
    store.features.get_or_create_feature_group.return_value = group
    group.insert.side_effect = RuntimeError("quota exceeded")
    store.upsert("failure_log", row())
    with pytest.raises(RuntimeError):
        store.flush()
    assert group.insert.call_count == 1


def test_empty_registry_has_no_model(tmp_path):
    store = make_store()
    store._registry.get_models.return_value = []
    assert store.load_model(tmp_path) is None


def test_empty_host_variable_is_removed_before_login(monkeypatch):
    """GitHub Actions passes an unset variable as "", which the client would treat as a host."""
    import os

    import hopsworks

    seen = {}

    def fake_login(**kwargs):
        seen["environ"] = os.environ.get("HOPSWORKS_HOST", "<unset>")
        raise RuntimeError("stop after login")

    monkeypatch.setenv("HOPSWORKS_HOST", "")
    monkeypatch.setattr(hopsworks, "login", fake_login)
    with pytest.raises(RuntimeError, match="stop after login"):
        HopsworksStore()
    assert seen["environ"] == "<unset>"
