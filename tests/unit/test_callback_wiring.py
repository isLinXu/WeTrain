"""Tests for callback SDK wiring (Experiment/bridge) and epoch-end semantics.

These cover the gaps closed in v0.2.x:
* ``Experiment.callbacks(...)`` makes the callback system reachable from the SDK.
* ``Goal.steps_per_epoch`` drives ``EPOCH_END`` firing in the owned step loop.
* ``GenericTrainingBridge`` fires ``EPOCH_END`` when the reported epoch advances.
"""

from __future__ import annotations

from wetrain.core.callback import Callback, CallbackHook
from wetrain.core.experiment import Experiment
from wetrain.core.goal import Goal


class RecordingCallback(Callback):
    """Record every hook invocation with its step and epoch."""

    name = "recording-callback"

    def __init__(self) -> None:
        self.events: list[tuple[str, int, int]] = []

    def _record(self, hook: CallbackHook, ctx) -> None:
        self.events.append((hook.value, ctx.step, ctx.state.epoch))

    def on_train_start(self, ctx) -> None:
        self._record(CallbackHook.TRAIN_START, ctx)

    def on_step_end(self, ctx) -> None:
        self._record(CallbackHook.STEP_END, ctx)

    def on_epoch_end(self, ctx) -> None:
        self._record(CallbackHook.EPOCH_END, ctx)

    def on_goal_reached(self, ctx) -> None:
        self._record(CallbackHook.GOAL_REACHED, ctx)

    def on_train_end(self, ctx) -> None:
        self._record(CallbackHook.TRAIN_END, ctx)

    def on_error(self, ctx) -> None:
        self._record(CallbackHook.ERROR, ctx)

    def hooks(self) -> list[str]:
        return [name for name, _step, _epoch in self.events]


def _linear_step(ctx):
    # Deterministic decreasing loss so the goal is never reached early.
    loss = 1.0 / (ctx.state.step + 1)
    return {"metrics": {"loss": loss}, "optimization": {"learning_rate": 0.01}}


def _build_experiment(tmp_path, cb, *, max_steps=4, steps_per_epoch=0) -> Experiment:
    return (
        Experiment("callback-wiring-test")
        .model("model", value=1.0)
        .optimizer("sgd", learning_rate=0.01)
        .goal(primary_metric="loss", direction="min", max_steps=max_steps, steps_per_epoch=steps_per_epoch)
        .artifacts(tmp_path)
        .callbacks(cb)
        .runtime(_linear_step)
    )


class TestExperimentCallbackWiring:
    def test_callbacks_fire_through_owned_loop(self, tmp_path):
        cb = RecordingCallback()
        _build_experiment(tmp_path, cb, max_steps=3).run()
        hooks = cb.hooks()
        assert hooks[0] == CallbackHook.TRAIN_START.value
        assert hooks.count(CallbackHook.STEP_END.value) == 3
        assert hooks[-1] == CallbackHook.TRAIN_END.value

    def test_callbacks_builder_registers_graph_node(self, tmp_path):
        cb = RecordingCallback()
        experiment = _build_experiment(tmp_path, cb)
        node = experiment.graph.get("callbacks")
        assert node.kind == "callbacks"
        assert "recording-callback" in node.config["callbacks"]

    def test_multiple_callbacks_all_fire(self, tmp_path):
        cb1 = RecordingCallback()
        cb2 = RecordingCallback()
        experiment = (
            Experiment("multi-cb")
            .model("model", value=1.0)
            .optimizer("sgd", learning_rate=0.01)
            .goal(primary_metric="loss", direction="min", max_steps=2)
            .artifacts(tmp_path)
            .callbacks(cb1, cb2)
            .runtime(_linear_step)
        )
        experiment.run()
        assert cb1.hooks().count(CallbackHook.STEP_END.value) == 2
        assert cb2.hooks().count(CallbackHook.STEP_END.value) == 2


class TestEpochEndInOwnedLoop:
    def test_epoch_end_disabled_by_default(self, tmp_path):
        cb = RecordingCallback()
        _build_experiment(tmp_path, cb, max_steps=4, steps_per_epoch=0).run()
        assert CallbackHook.EPOCH_END.value not in cb.hooks()

    def test_epoch_end_fires_on_boundary(self, tmp_path):
        cb = RecordingCallback()
        _build_experiment(tmp_path, cb, max_steps=4, steps_per_epoch=2).run()
        epoch_events = [e for e in cb.events if e[0] == CallbackHook.EPOCH_END.value]
        # max_steps=4, steps_per_epoch=2 -> boundaries at step 2 and step 4
        assert [step for _hook, step, _epoch in epoch_events] == [2, 4]
        assert [epoch for _hook, _step, epoch in epoch_events] == [1, 2]

    def test_state_epoch_tracks_boundaries(self, tmp_path):
        cb = RecordingCallback()
        result = _build_experiment(tmp_path, cb, max_steps=6, steps_per_epoch=3).run()
        assert result.state.epoch == 2


class TestGoalEpochHelpers:
    def test_epoch_for_step_disabled(self):
        goal = Goal(steps_per_epoch=0)
        assert goal.epoch_for_step(5) is None
        assert goal.is_epoch_boundary(5) is False

    def test_epoch_for_step_enabled(self):
        goal = Goal(steps_per_epoch=3)
        assert goal.epoch_for_step(1) == 1
        assert goal.epoch_for_step(3) == 1
        assert goal.epoch_for_step(4) == 2
        assert goal.is_epoch_boundary(3) is True
        assert goal.is_epoch_boundary(4) is False


class TestBridgeEpochEnd:
    def test_bridge_fires_epoch_end_when_epoch_advances(self, tmp_path):
        cb = RecordingCallback()
        bridge = (
            Experiment("bridge-epoch")
            .model("model", value=1.0)
            .optimizer("sgd", learning_rate=0.01)
            .goal(primary_metric="loss", direction="min", max_steps=10)
            .artifacts(tmp_path)
            .callbacks(cb)
            .bridge()
        )
        for step in range(1, 5):
            epoch = (step - 1) // 2 + 1  # 2 steps per epoch
            bridge.observe_step(step=step, epoch=epoch, metrics={"loss": 1.0 / step})
        bridge.finish()
        epoch_steps = [step for hook, step, _epoch in cb.events if hook == CallbackHook.EPOCH_END.value]
        # epoch starts at 0: advances to 1 at step 1, to 2 at step 3.
        assert epoch_steps == [1, 3]

    def test_bridge_no_epoch_end_without_epoch_arg(self, tmp_path):
        cb = RecordingCallback()
        bridge = (
            Experiment("bridge-no-epoch")
            .model("model", value=1.0)
            .optimizer("sgd", learning_rate=0.01)
            .goal(primary_metric="loss", direction="min", max_steps=10)
            .artifacts(tmp_path)
            .callbacks(cb)
            .bridge()
        )
        for step in range(1, 4):
            bridge.observe_step(step=step, metrics={"loss": 1.0 / step})
        bridge.finish()
        assert CallbackHook.EPOCH_END.value not in cb.hooks()
