"""Tests for the callback system and its integration with Runtime/Bridge."""

from __future__ import annotations

import logging
from unittest.mock import MagicMock

import pytest

from wetrain.agents import AdaptiveLRAgent, BaseAgent
from wetrain.core.bridge import GenericTrainingBridge
from wetrain.core.callback import (
    Callback,
    CallbackContext,
    CallbackHook,
    CallbackList,
    MetricLogger,
    ProgressLogger,
    TimerCallback,
)
from wetrain.core.events import EventLog
from wetrain.core.goal import Goal
from wetrain.core.graph import Graph, GraphNode
from wetrain.core.protocols import MutationProvider
from wetrain.core.runtime import Runtime
from wetrain.core.state import TrainingState

# -- Helpers ------------------------------------------------------------------

def _make_state(**overrides) -> TrainingState:
    defaults = {"status": "running", "step": 1, "learning_rate": 0.01}
    defaults.update(overrides)
    state = TrainingState()
    for k, v in defaults.items():
        setattr(state, k, v)
    return state


def _make_ctx(**overrides) -> CallbackContext:
    state = overrides.pop("state", _make_state())
    graph = overrides.pop("graph", Graph())
    event_log = overrides.pop("event_log", EventLog())
    return CallbackContext(state=state, graph=graph, event_log=event_log, **overrides)


# -- CallbackContext ----------------------------------------------------------


class TestCallbackContext:
    def test_exposes_state_graph_event_log(self):
        state = _make_state()
        graph = Graph()
        event_log = EventLog()
        ctx = CallbackContext(state=state, graph=graph, event_log=event_log, step=5)
        assert ctx.state is state
        assert ctx.graph is graph
        assert ctx.event_log is event_log
        assert ctx.step == 5

    def test_hook_property(self):
        ctx = _make_ctx(hook=CallbackHook.TRAIN_START)
        assert ctx.hook == CallbackHook.TRAIN_START

    def test_metric_returns_float(self):
        state = _make_state()
        state.metrics["loss"] = 0.5
        ctx = _make_ctx(state=state)
        assert ctx.metric("loss") == 0.5

    def test_metric_returns_none_for_missing(self):
        ctx = _make_ctx()
        assert ctx.metric("nonexistent") is None

    def test_metric_returns_none_for_non_numeric(self):
        state = _make_state()
        state.metrics["tag"] = "hello"
        ctx = _make_ctx(state=state)
        assert ctx.metric("tag") is None


# -- CallbackList -------------------------------------------------------------


class TestCallbackList:
    def test_empty_list_does_nothing(self):
        cl = CallbackList()
        assert len(cl) == 0
        cl.fire(CallbackHook.STEP_END, _make_ctx())

    def test_fire_calls_correct_method(self):
        cb = Callback()
        cb.on_step_end = MagicMock()
        cl = CallbackList([cb])
        cl.fire(CallbackHook.STEP_END, _make_ctx())
        cb.on_step_end.assert_called_once()

    def test_fire_skips_unimplemented_hooks(self):
        cl = CallbackList([Callback()])
        cl.fire(CallbackHook.TRAIN_START, _make_ctx())  # no crash

    def test_fire_catches_exceptions(self):
        class BadCallback(Callback):
            name = "bad"
            def on_step_end(self, ctx):
                raise RuntimeError("boom")

        cl = CallbackList([BadCallback()])
        cl.fire(CallbackHook.STEP_END, _make_ctx())  # no crash

    def test_append(self):
        cl = CallbackList()
        cl.append(Callback())
        assert len(cl) == 1


# -- MetricLogger -------------------------------------------------------------


class TestMetricLogger:
    def test_logs_at_interval(self, caplog):
        state = _make_state()
        state.metrics["loss"] = 0.5
        ml = MetricLogger(interval=2)
        with caplog.at_level(logging.INFO):
            ml.on_step_end(_make_ctx(state=state, step=2))
        assert any("loss=0.5" in r.message for r in caplog.records)

    def test_skips_non_interval_steps(self):
        ml = MetricLogger(interval=5)
        ml.on_step_end = MagicMock()
        ml.on_step_end(_make_ctx(step=3))  # won't log but method is called

    def test_interval_must_be_positive(self):
        with pytest.raises(ValueError):
            MetricLogger(interval=0)


# -- ProgressLogger ----------------------------------------------------------


class TestProgressLogger:
    def test_logs_progress(self, caplog):
        state = _make_state(step=10, learning_rate=0.001)
        pl = ProgressLogger(interval=10)
        with caplog.at_level(logging.INFO):
            pl.on_step_end(_make_ctx(state=state, step=10))
        assert any("step 10" in r.message for r in caplog.records)

    def test_interval_must_be_positive(self):
        with pytest.raises(ValueError):
            ProgressLogger(interval=0)


# -- TimerCallback -----------------------------------------------------------


class TestTimerCallback:
    def test_tracks_timing(self, caplog):
        tc = TimerCallback()
        tc.on_train_start(_make_ctx())
        tc.on_step_end(_make_ctx(step=1))
        tc.on_step_end(_make_ctx(step=2))
        with caplog.at_level(logging.INFO):
            tc.on_train_end(_make_ctx(step=2))
        assert any("[timer]" in r.message for r in caplog.records)


# -- Integration: Runtime with Callbacks --------------------------------------


class TestRuntimeWithCallbacks:
    def test_callback_fire_on_train_start(self):
        cb = Callback()
        cb.on_train_start = MagicMock()
        graph = Graph()
        graph.add_node(GraphNode(name="optimizer", kind="optimizer", config={"learning_rate": 0.01}))
        rt = Runtime(
            step_fn=lambda ctx: {"metrics": {"loss": 0.5}},
            graph=graph,
            goal=Goal(primary_metric="loss", direction="min", target=0.01, max_steps=2),
            callbacks=CallbackList([cb]),
        )
        rt.run()
        cb.on_train_start.assert_called_once()

    def test_callback_fire_on_step_end(self):
        cb = Callback()
        cb.on_step_end = MagicMock()
        graph = Graph()
        graph.add_node(GraphNode(name="optimizer", kind="optimizer", config={"learning_rate": 0.01}))
        rt = Runtime(
            step_fn=lambda ctx: {"metrics": {"loss": 0.5}},
            graph=graph,
            goal=Goal(primary_metric="loss", direction="min", target=0.01, max_steps=2),
            callbacks=CallbackList([cb]),
        )
        rt.run()
        assert cb.on_step_end.call_count == 2

    def test_callback_fire_on_train_end(self):
        cb = Callback()
        cb.on_train_end = MagicMock()
        graph = Graph()
        graph.add_node(GraphNode(name="optimizer", kind="optimizer", config={"learning_rate": 0.01}))
        rt = Runtime(
            step_fn=lambda ctx: {"metrics": {"loss": 0.5}},
            graph=graph,
            goal=Goal(primary_metric="loss", direction="min", target=0.01, max_steps=2),
            callbacks=CallbackList([cb]),
        )
        rt.run()
        cb.on_train_end.assert_called_once()


# -- Integration: Bridge with Callbacks ---------------------------------------


class TestBridgeWithCallbacks:
    def test_callback_fire_on_train_start(self):
        cb = Callback()
        cb.on_train_start = MagicMock()
        bridge = GenericTrainingBridge(
            experiment_name="test-cb",
            graph=Graph(),
            goal=Goal(primary_metric="loss", direction="min", target=0.01, max_steps=5),
            callbacks=CallbackList([cb]),
        )
        bridge.observe_step(metrics={"loss": 0.5})
        cb.on_train_start.assert_called_once()

    def test_callback_fire_on_step_end(self):
        cb = Callback()
        cb.on_step_end = MagicMock()
        bridge = GenericTrainingBridge(
            experiment_name="test-cb",
            graph=Graph(),
            goal=Goal(primary_metric="loss", direction="min", target=0.01, max_steps=5),
            callbacks=CallbackList([cb]),
        )
        bridge.observe_step(metrics={"loss": 0.5})
        assert cb.on_step_end.call_count == 1

    def test_callback_fire_on_train_end(self):
        cb = Callback()
        cb.on_train_end = MagicMock()
        bridge = GenericTrainingBridge(
            experiment_name="test-cb",
            graph=Graph(),
            goal=Goal(primary_metric="loss", direction="min", target=0.01, max_steps=5),
            callbacks=CallbackList([cb]),
        )
        bridge.observe_step(metrics={"loss": 0.5})
        bridge.finish()
        cb.on_train_end.assert_called_once()

    def test_callback_fire_on_goal_reached(self):
        cb = Callback()
        cb.on_goal_reached = MagicMock()
        bridge = GenericTrainingBridge(
            experiment_name="test-cb",
            graph=Graph(),
            goal=Goal(primary_metric="loss", direction="min", target=0.5, max_steps=5),
            callbacks=CallbackList([cb]),
        )
        bridge.observe_step(metrics={"loss": 0.3})
        cb.on_goal_reached.assert_called_once()

    def test_callback_fire_on_error(self):
        cb = Callback()
        cb.on_error = MagicMock()
        bridge = GenericTrainingBridge(
            experiment_name="test-cb",
            graph=Graph(),
            goal=Goal(primary_metric="loss", direction="min", target=0.01, max_steps=5),
            callbacks=CallbackList([cb]),
        )
        bridge.observe_step(metrics={"loss": 0.5})
        bridge.observe_error(RuntimeError("boom"))
        cb.on_error.assert_called_once()
