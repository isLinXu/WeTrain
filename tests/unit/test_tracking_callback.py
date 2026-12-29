from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from wetrain.core.callback import CallbackContext, CallbackHook, TrackingCallback
from wetrain.core.events import EventLog
from wetrain.core.graph import Graph, GraphNode
from wetrain.core.state import TrainingState
from wetrain.ops.tracking import TrackerHub, WandBTracker


class TestTrackingCallback:
    def _make_ctx(
        self,
        state: TrainingState | None = None,
        graph: Graph | None = None,
        step: int = 1,
    ) -> CallbackContext:
        return CallbackContext(
            state=state or TrainingState(),
            graph=graph or Graph(),
            event_log=EventLog(),
            step=step,
            hook=CallbackHook.STEP_END,
        )

    def test_init_validates_interval(self):
        hub = TrackerHub()
        with pytest.raises(ValueError, match="interval must be >= 1"):
            TrackingCallback(hub, interval=0)

    def test_on_train_start_logs_config(self):
        hub = TrackerHub()
        wandb_tracker = WandBTracker()
        mock_run = MagicMock()
        wandb_tracker._run = mock_run
        hub.add(wandb_tracker)

        cb = TrackingCallback(hub)
        graph = Graph()
        graph.add_node(GraphNode(name="model", kind="model", config={"arch": "resnet"}))
        ctx = self._make_ctx(graph=graph)

        cb.on_train_start(ctx)
        mock_run.config.update.assert_called_once_with({"model": {"arch": "resnet"}})

    def test_on_step_end_logs_metrics(self):
        hub = TrackerHub()
        wandb_tracker = WandBTracker()
        mock_run = MagicMock()
        wandb_tracker._run = mock_run
        hub.add(wandb_tracker)

        cb = TrackingCallback(hub, metrics=["loss", "acc"], interval=1)
        state = TrainingState()
        state.metrics = {"loss": 0.5, "acc": 0.9}
        ctx = self._make_ctx(state=state, step=10)

        cb.on_step_end(ctx)
        mock_run.log.assert_called_once()
        logged = mock_run.log.call_args[0][0]
        assert "loss" in logged
        assert "acc" in logged

    def test_on_step_end_respects_interval(self):
        hub = TrackerHub()
        wandb_tracker = WandBTracker()
        mock_run = MagicMock()
        wandb_tracker._run = mock_run
        hub.add(wandb_tracker)

        cb = TrackingCallback(hub, interval=3)
        state = TrainingState()
        state.metrics = {"loss": 0.5}
        ctx = self._make_ctx(state=state, step=2)

        cb.on_step_end(ctx)
        mock_run.log.assert_not_called()

    def test_on_step_end_logs_system_metrics(self):
        hub = TrackerHub()
        wandb_tracker = WandBTracker()
        mock_run = MagicMock()
        wandb_tracker._run = mock_run
        hub.add(wandb_tracker)

        cb = TrackingCallback(hub, metrics=["loss"], log_system_metrics=True)
        state = TrainingState()
        state.metrics = {"loss": 0.5}
        state.learning_rate = 0.001
        state.epoch = 2
        ctx = self._make_ctx(state=state, step=5)

        cb.on_step_end(ctx)
        logged = mock_run.log.call_args[0][0]
        assert "system/learning_rate" in logged
        assert "system/epoch" in logged

    def test_on_step_end_no_system_metrics_when_disabled(self):
        hub = TrackerHub()
        wandb_tracker = WandBTracker()
        mock_run = MagicMock()
        wandb_tracker._run = mock_run
        hub.add(wandb_tracker)

        cb = TrackingCallback(hub, metrics=["loss"], log_system_metrics=False)
        state = TrainingState()
        state.metrics = {"loss": 0.5}
        state.learning_rate = 0.001
        ctx = self._make_ctx(state=state, step=5)

        cb.on_step_end(ctx)
        logged = mock_run.log.call_args[0][0]
        assert "system/learning_rate" not in logged

    def test_on_epoch_end_logs_epoch_metrics(self):
        hub = TrackerHub()
        wandb_tracker = WandBTracker()
        mock_run = MagicMock()
        wandb_tracker._run = mock_run
        hub.add(wandb_tracker)

        cb = TrackingCallback(hub, metrics=["loss"], log_on_epoch_end=True)
        state = TrainingState()
        state.metrics = {"loss": 0.4}
        state.epoch = 3
        ctx = self._make_ctx(state=state, step=30)

        cb.on_epoch_end(ctx)
        logged = mock_run.log.call_args[0][0]
        assert "epoch/loss" in logged
        assert "system/epoch" in logged

    def test_on_epoch_end_skipped_when_disabled(self):
        hub = TrackerHub()
        wandb_tracker = WandBTracker()
        mock_run = MagicMock()
        wandb_tracker._run = mock_run
        hub.add(wandb_tracker)

        cb = TrackingCallback(hub, log_on_epoch_end=False)
        ctx = self._make_ctx()

        cb.on_epoch_end(ctx)
        mock_run.log.assert_not_called()

    def test_on_train_end_logs_summary(self):
        hub = TrackerHub()
        wandb_tracker = WandBTracker()
        mock_run = MagicMock()
        wandb_tracker._run = mock_run
        hub.add(wandb_tracker)

        cb = TrackingCallback(hub, log_on_train_end=True)
        state = TrainingState()
        state.best_metric = 0.95
        ctx = self._make_ctx(state=state, step=100)

        cb.on_train_start(ctx)  # start timer
        cb.on_train_end(ctx)

        logged: dict[str, float] = {}
        for call in mock_run.log.call_args_list:
            logged.update(call[0][0])
        assert "train/total_time" in logged
        assert "train/best_metric" in logged
        mock_run.finish.assert_called_once()

    def test_on_train_end_skipped_when_disabled(self):
        hub = TrackerHub()
        wandb_tracker = WandBTracker()
        mock_run = MagicMock()
        wandb_tracker._run = mock_run
        hub.add(wandb_tracker)

        cb = TrackingCallback(hub, log_on_train_end=False, log_control_plane=False)
        ctx = self._make_ctx(step=100)

        cb.on_train_end(ctx)
        mock_run.log.assert_not_called()
        # finish is still called to clean up resources
        mock_run.finish.assert_called_once()

    def test_on_error_logs_and_finishes(self):
        hub = TrackerHub()
        wandb_tracker = WandBTracker()
        mock_run = MagicMock()
        wandb_tracker._run = mock_run
        hub.add(wandb_tracker)

        cb = TrackingCallback(hub)
        ctx = self._make_ctx(step=50)

        cb.on_error(ctx)
        logged = mock_run.log.call_args[0][0]
        assert "system/error" in logged
        mock_run.finish.assert_called_once()

    def test_gracefully_handles_tracker_exceptions(self):
        """Ensure callback exceptions do not propagate and break training."""
        hub = TrackerHub()
        wandb_tracker = WandBTracker()
        wandb_tracker._run = MagicMock()
        wandb_tracker._run.log.side_effect = RuntimeError("network error")
        hub.add(wandb_tracker)

        cb = TrackingCallback(hub)
        state = TrainingState()
        state.metrics = {"loss": 0.5}
        ctx = self._make_ctx(state=state, step=1)

        # Should not raise
        cb.on_step_end(ctx)

    def test_empty_hub_does_not_crash(self):
        hub = TrackerHub()
        cb = TrackingCallback(hub)
        ctx = self._make_ctx()

        # Should not raise
        cb.on_train_start(ctx)
        cb.on_step_end(ctx)
        cb.on_epoch_end(ctx)
        cb.on_train_end(ctx)
        cb.on_error(ctx)
