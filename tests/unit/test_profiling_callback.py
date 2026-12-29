"""Tests for ProfilingCallback integration with the Runtime Performance Harness."""

from __future__ import annotations

import json
import logging
from unittest.mock import MagicMock

import pytest

from wetrain.core.callback import CallbackContext, ProfilingCallback, TrackingCallback
from wetrain.core.events import EventLog
from wetrain.core.graph import Graph
from wetrain.core.state import TrainingState


def _make_state(**overrides) -> TrainingState:
    state = TrainingState()
    for k, v in overrides.items():
        setattr(state, k, v)
    return state


def _make_ctx(**overrides) -> CallbackContext:
    state = overrides.pop("state", _make_state())
    graph = overrides.pop("graph", Graph())
    event_log = overrides.pop("event_log", EventLog())
    return CallbackContext(state=state, graph=graph, event_log=event_log, **overrides)


class TestProfilingCallback:
    def test_interval_must_be_positive(self) -> None:
        with pytest.raises(ValueError):
            ProfilingCallback(interval=0)

    def test_records_steps_with_diagnostics(self) -> None:
        cb = ProfilingCallback(interval=1)
        state = _make_state(step=1)
        state.diagnostics["latency_breakdown"] = {
            "total_ms": 10.0,
            "data_loading_ms": 1.0,
            "forward_ms": 2.0,
            "backward_ms": 3.0,
            "optimizer_ms": 4.0,
            "metric_collection_ms": 0.0,
        }
        cb.on_step_end(_make_ctx(state=state, step=1))
        assert len(cb._profiler.records) == 1
        assert cb._profiler.records[0].step == 1
        assert cb._profiler.records[0].total_ms == 10.0

    def test_records_steps_with_history_fallback(self) -> None:
        cb = ProfilingCallback(interval=1)
        state = _make_state(step=1)
        state.history["metrics.step_latency_ms"] = [(1, 10.0)]
        state.history["metrics.data_loading_ms"] = [(1, 1.0)]
        state.history["metrics.forward_ms"] = [(1, 2.0)]
        cb.on_step_end(_make_ctx(state=state, step=1))
        assert len(cb._profiler.records) == 1
        assert cb._profiler.records[0].total_ms == 10.0
        assert cb._profiler.records[0].data_loading_ms == 1.0
        assert cb._profiler.records[0].forward_ms == 2.0

    def test_interval_skips_non_interval_steps(self) -> None:
        cb = ProfilingCallback(interval=2)
        state = _make_state(step=1)
        state.diagnostics["latency_breakdown"] = {"total_ms": 10.0}
        cb.on_step_end(_make_ctx(state=state, step=1))
        assert len(cb._profiler.records) == 0
        cb.on_step_end(_make_ctx(state=state, step=2))
        assert len(cb._profiler.records) == 1
        assert cb._profiler.records[0].step == 2

    def test_disabled_does_not_record(self) -> None:
        cb = ProfilingCallback(enabled=False)
        state = _make_state(step=1)
        state.diagnostics["latency_breakdown"] = {"total_ms": 10.0}
        cb.on_step_end(_make_ctx(state=state, step=1))
        assert len(cb._profiler.records) == 0

    def test_generates_report_on_train_end(self, caplog) -> None:
        cb = ProfilingCallback(interval=1)
        state = _make_state(step=1)
        state.diagnostics["latency_breakdown"] = {
            "total_ms": 10.0,
            "data_loading_ms": 1.0,
            "forward_ms": 2.0,
            "backward_ms": 3.0,
            "optimizer_ms": 4.0,
            "metric_collection_ms": 0.0,
        }
        cb.on_step_end(_make_ctx(state=state, step=1))
        with caplog.at_level(logging.INFO):
            cb.on_train_end(_make_ctx(state=state, step=1))
        assert any("WeTrain Runtime Performance Report" in r.message for r in caplog.records)

    def test_no_report_when_no_records(self, caplog) -> None:
        cb = ProfilingCallback(interval=1)
        with caplog.at_level(logging.INFO):
            cb.on_train_end(_make_ctx(step=1))
        assert not any("WeTrain Runtime Performance Report" in r.message for r in caplog.records)

    def test_export_path_writes_json(self, tmp_path) -> None:
        path = tmp_path / "report.json"
        cb = ProfilingCallback(interval=1, export_path=str(path))
        state = _make_state(step=1)
        state.diagnostics["latency_breakdown"] = {
            "total_ms": 10.0,
            "data_loading_ms": 1.0,
            "forward_ms": 2.0,
            "backward_ms": 3.0,
            "optimizer_ms": 4.0,
            "metric_collection_ms": 0.0,
        }
        cb.on_step_end(_make_ctx(state=state, step=1))
        cb.on_train_end(_make_ctx(state=state, step=1))
        assert path.exists()
        data = json.loads(path.read_text())
        assert data["version"] == "1.0"
        assert "summary" in data
        assert "bottlenecks" in data

    def test_no_crash_on_empty_diagnostics_or_history(self) -> None:
        cb = ProfilingCallback(interval=1)
        state = _make_state(step=1)
        cb.on_step_end(_make_ctx(state=state, step=1))
        assert len(cb._profiler.records) == 0
        cb.on_train_end(_make_ctx(state=state, step=1))
        # Should not crash

    def test_history_fallback_with_bare_keys(self) -> None:
        cb = ProfilingCallback(interval=1)
        state = _make_state(step=1)
        state.history["step_latency_ms"] = [(1, 10.0)]
        state.history["data_loading_ms"] = [(1, 1.0)]
        cb.on_step_end(_make_ctx(state=state, step=1))
        assert len(cb._profiler.records) == 1
        assert cb._profiler.records[0].total_ms == 10.0
        assert cb._profiler.records[0].data_loading_ms == 1.0

    def test_tracking_callback_reports_work_normalized_latency(self) -> None:
        hub = MagicMock()
        cb = TrackingCallback(hub, log_on_train_end=False)
        state = _make_state(status="completed", step=2)
        state.diagnostics["latency_breakdown"] = {"total_ms": 6.0}
        state.history["metrics.step_latency_ms"] = [(1, 4.0), (2, 6.0)]
        state.history["data.work_units"] = [(1, 2.0), (2, 4.0)]
        state.categorical_history["data.work_unit_name"] = [(1, "tokens"), (2, "tokens")]
        state.data = {"work_units": 4.0, "work_unit_name": "tokens"}

        cb.on_train_end(_make_ctx(state=state, step=2))

        metrics = hub.log_scalars.call_args.args[0]
        assert metrics["harness/total_work_units"] == 6.0
        assert metrics["harness/mean_latency_ms_per_work_unit"] == pytest.approx(10.0 / 6.0)
