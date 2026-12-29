"""Unit tests for harness tracking integration."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from wetrain.harness import BottleneckAnalyzer, HarnessReporter, StepProfiler


class TestEmitToTracker:
    def _make_reporter(self, n: int = 25) -> HarnessReporter:
        profiler = StepProfiler()
        for i in range(n):
            profiler.record(
                i + 1,
                {
                    "latency_breakdown": {
                        "total_ms": float(10 + i * 0.1),
                        "data_loading_ms": 1.0,
                        "forward_ms": 4.0,
                        "backward_ms": 3.0,
                        "optimizer_ms": 1.0,
                        "metric_collection_ms": 0.5,
                    }
                },
            )
        analyzer = BottleneckAnalyzer()
        return HarnessReporter(profiler=profiler, analyzer=analyzer)

    def test_emit_to_tracker_with_mock_hub(self):
        reporter = self._make_reporter()
        hub = MagicMock()
        reporter.emit_to_tracker(hub)
        hub.log_scalars.assert_called_once()
        metrics = hub.log_scalars.call_args[0][0]
        assert "harness/summary_mean_total_ms" in metrics
        assert "harness/bottleneck_count" in metrics
        assert "harness/slowest_step_ms" in metrics
        assert "harness/trend_slope" in metrics

    def test_emit_to_tracker_gracefully_handles_none_hub(self):
        reporter = self._make_reporter()
        reporter.emit_to_tracker(None)  # should not raise

    def test_emit_to_tracker_gracefully_handles_empty_profiler(self):
        profiler = StepProfiler()
        analyzer = BottleneckAnalyzer()
        reporter = HarnessReporter(profiler=profiler, analyzer=analyzer)
        hub = MagicMock()
        reporter.emit_to_tracker(hub)
        hub.log_scalars.assert_called_once()
        metrics = hub.log_scalars.call_args[0][0]
        assert "harness/summary_mean_total_ms" not in metrics
        assert metrics["harness/bottleneck_count"] == 0.0
        assert "harness/slowest_step_ms" not in metrics
        assert "harness/trend_slope" not in metrics

    def test_bottleneck_metrics_are_dispatched(self):
        # Create records that trigger a forward bottleneck
        profiler = StepProfiler()
        for i in range(20):
            profiler.record(
                i + 1,
                {
                    "latency_breakdown": {
                        "total_ms": 10.0,
                        "data_loading_ms": 1.0,
                        "forward_ms": 8.0,
                        "backward_ms": 0.5,
                        "optimizer_ms": 0.5,
                        "metric_collection_ms": 0.5,
                    }
                },
            )
        analyzer = BottleneckAnalyzer()
        reporter = HarnessReporter(profiler=profiler, analyzer=analyzer)
        hub = MagicMock()
        reporter.emit_to_tracker(hub)
        metrics = hub.log_scalars.call_args[0][0]
        assert "harness/bottleneck/forward" in metrics
        assert metrics["harness/bottleneck/forward"] == 5.0  # critical

    def test_emit_to_tracker_handles_hub_exception(self):
        reporter = self._make_reporter()
        hub = MagicMock()
        hub.log_scalars.side_effect = RuntimeError("network error")
        reporter.emit_to_tracker(hub)  # should not raise

    def test_emit_to_tracker_severity_mapping(self):
        # Create records that trigger multiple bottleneck severities
        profiler = StepProfiler()
        for i in range(20):
            profiler.record(
                i + 1,
                {
                    "latency_breakdown": {
                        "total_ms": 10.0,
                        "data_loading_ms": 4.0,  # HIGH ratio > 0.30
                        "forward_ms": 1.0,
                        "backward_ms": 0.5,
                        "optimizer_ms": 0.5,
                        "metric_collection_ms": 0.5,
                    }
                },
            )
        analyzer = BottleneckAnalyzer()
        reporter = HarnessReporter(profiler=profiler, analyzer=analyzer)
        hub = MagicMock()
        reporter.emit_to_tracker(hub)
        metrics = hub.log_scalars.call_args[0][0]
        assert "harness/bottleneck/data_loading" in metrics
        assert metrics["harness/bottleneck/data_loading"] == 4.0  # high


class TestTrackingCallbackHarnessIntegration:
    def test_on_train_end_emits_harness_when_latency_breakdown_present(self):
        from wetrain.core.callback import CallbackContext, TrackingCallback
        from wetrain.core.events import EventLog
        from wetrain.core.graph import Graph
        from wetrain.core.state import TrainingState
        from wetrain.ops.tracking import TrackerHub, WandBTracker

        hub = TrackerHub()
        wandb_tracker = WandBTracker()
        mock_run = MagicMock()
        wandb_tracker._run = mock_run
        hub.add(wandb_tracker)

        cb = TrackingCallback(hub, log_on_train_end=False)
        state = TrainingState()
        state.diagnostics["latency_breakdown"] = {
            "total_ms": 15.0,
            "data_loading_ms": 2.0,
            "forward_ms": 5.0,
            "backward_ms": 4.0,
            "optimizer_ms": 2.0,
            "metric_collection_ms": 1.0,
        }
        ctx = CallbackContext(state=state, graph=Graph(), event_log=EventLog(), step=1)

        cb.on_train_end(ctx)
        # Should have logged harness metrics
        calls = [c[0][0] for c in mock_run.log.call_args_list]
        keys = set()
        for c in calls:
            keys.update(c.keys())
        assert any("harness/" in k for k in keys)

    def test_on_train_end_skips_harness_when_no_latency_breakdown(self):
        from wetrain.core.callback import CallbackContext, TrackingCallback
        from wetrain.core.events import EventLog
        from wetrain.core.graph import Graph
        from wetrain.core.state import TrainingState
        from wetrain.ops.tracking import TrackerHub, WandBTracker

        hub = TrackerHub()
        wandb_tracker = WandBTracker()
        mock_run = MagicMock()
        wandb_tracker._run = mock_run
        hub.add(wandb_tracker)

        cb = TrackingCallback(hub, log_on_train_end=False)
        state = TrainingState()
        ctx = CallbackContext(state=state, graph=Graph(), event_log=EventLog(), step=1)

        cb.on_train_end(ctx)
        calls = [c[0][0] for c in mock_run.log.call_args_list]
        keys = set()
        for c in calls:
            keys.update(c.keys())
        assert not any("harness/" in k for k in keys)
