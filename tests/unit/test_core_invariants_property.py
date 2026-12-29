"""Property-based regression tests for core training-control invariants."""

from __future__ import annotations

import tempfile
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, invariant, rule

from wetrain import AgentDecision, EventLog, MutationHandler, RollbackGuard, RollbackPolicy
from wetrain.core.goal import Goal
from wetrain.core.graph import Graph, GraphNode
from wetrain.core.runtime import Runtime
from wetrain.core.state import StateHistoryConfig, TrainingState
from wetrain.memory.checkpoint import CheckpointManager

finite = st.floats(min_value=-10_000.0, max_value=10_000.0, allow_nan=False, allow_infinity=False)
positive_finite = st.floats(min_value=1e-6, max_value=10.0, allow_nan=False, allow_infinity=False)
json_scalar = st.none() | st.booleans() | st.integers(min_value=-1000, max_value=1000) | finite | st.text(max_size=12)
json_value = st.recursive(
    json_scalar,
    lambda children: st.lists(children, max_size=3)
    | st.dictionaries(st.text(min_size=1, max_size=8), children, max_size=3),
    max_leaves=8,
)


def _mutate_value(value: Any) -> None:
    if isinstance(value, dict):
        value["__clone_mutation__"] = True
        for item in list(value.values()):
            _mutate_value(item)
    elif isinstance(value, list):
        value.append("__clone_mutation__")
        for item in list(value):
            _mutate_value(item)


def _mutate_cloned_state(cloned: TrainingState) -> None:
    for layer_name in ("metrics", "optimization", "representation", "runtime", "data", "diagnostics"):
        layer = getattr(cloned, layer_name)
        for key in list(layer):
            _mutate_value(layer[key])
        layer["__clone_mutation__"] = True
    for series in cloned.history.values():
        series.append((999_999, 123.0))
    for series in cloned.categorical_history.values():
        series.append((999_999, "clone-mutation"))
    cloned.history["__clone_mutation__"] = [(999_999, 123.0)]
    cloned.categorical_history["__clone_mutation__"] = [(999_999, "clone-mutation")]
    cloned.history_config.enabled = not cloned.history_config.enabled
    cloned.history_config.layers.add("__clone_mutation__")


@given(
    step=st.integers(min_value=0, max_value=10_000),
    epoch=st.integers(min_value=0, max_value=100),
    loss=finite,
    gradient_norm=finite,
    activation=finite,
    work_units=finite,
    learning_rate=finite,
    best_metric=finite,
    goal_progress=finite,
    diagnostics=st.dictionaries(st.text(min_size=1, max_size=8), json_value, max_size=4),
    history_points=st.lists(
        st.tuples(st.integers(min_value=0, max_value=10_000), finite),
        min_size=1,
        max_size=6,
    ),
)
@settings(max_examples=30, deadline=None)
def test_training_state_deepcopy_preserves_values_and_write_isolation(
    step: int,
    epoch: int,
    loss: float,
    gradient_norm: float,
    activation: float,
    work_units: float,
    learning_rate: float,
    best_metric: float,
    goal_progress: float,
    diagnostics: dict[str, Any],
    history_points: list[tuple[int, float]],
) -> None:
    state = TrainingState(
        step=step,
        epoch=epoch,
        status="running",
        learning_rate=learning_rate,
        best_metric=best_metric,
        goal_progress=goal_progress,
        history_config=StateHistoryConfig(enabled=True, max_points=None),
    )
    state.metrics["loss"] = loss
    state.optimization["gradient_norm"] = gradient_norm
    state.representation["activation_abs_mean"] = activation
    state.runtime["device"] = "cpu"
    state.data["work_units"] = work_units
    state.data["work_unit_name"] = "samples"
    state.diagnostics.update(diagnostics)
    state.history["loss"] = list(history_points)
    state.categorical_history["data.work_unit_name"] = [(item, "samples") for item, _ in history_points]
    state.updated_metrics = frozenset({"loss"})

    before = {
        layer_name: deepcopy(dict(getattr(state, layer_name)))
        for layer_name in ("metrics", "optimization", "representation", "runtime", "data", "diagnostics")
    }
    before_history = deepcopy(state.history)
    before_categorical_history = deepcopy(state.categorical_history)
    before_config = state.history_config.to_dict()
    original_layer_map = state._layer_map

    cloned = deepcopy(state)

    assert cloned is not state
    assert cloned.step == step
    assert cloned.epoch == epoch
    assert cloned.timeline_id == state.timeline_id
    assert cloned.updated_metrics == frozenset({"loss"})
    assert cloned.history_config is not state.history_config
    assert cloned.history_config.layers is not state.history_config.layers
    assert cloned._layer_map is not original_layer_map
    for layer_name in before:
        cloned_layer = getattr(cloned, layer_name)
        original_layer = getattr(state, layer_name)
        assert cloned_layer is not original_layer
        assert dict(cloned_layer) == before[layer_name]
    for name, series in state.history.items():
        assert cloned.history[name] is not series
    for name, series in state.categorical_history.items():
        assert cloned.categorical_history[name] is not series

    _mutate_cloned_state(cloned)

    for layer_name, expected in before.items():
        assert dict(getattr(state, layer_name)) == expected
    assert state.history == before_history
    assert state.categorical_history == before_categorical_history
    assert state.history_config.to_dict() == before_config
    assert state.timeline_id == cloned.timeline_id


@given(
    initial_lr=positive_finite,
    mutated_lr=positive_finite,
    baseline_loss=finite,
    regression_delta=st.floats(min_value=0.001, max_value=100.0, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=30, deadline=None)
def test_rollback_snapshot_is_write_isolated_and_restore_is_repeatable(
    initial_lr: float,
    mutated_lr: float,
    baseline_loss: float,
    regression_delta: float,
) -> None:
    graph = Graph().add_node(
        GraphNode(
            name="optimizer",
            kind="optimizer",
            config={"learning_rate": initial_lr, "schedule": {"steps": [initial_lr]}},
        )
    )
    state = TrainingState(
        step=1,
        status="running",
        metrics={"loss": baseline_loss},
        optimization={"learning_rate": initial_lr},
        learning_rate=initial_lr,
    )
    goal = Goal(primary_metric="loss", direction="min")
    log = EventLog()
    guard = RollbackGuard(policy=RollbackPolicy(window_steps=1, max_regression=0.0, magnitude_guard_factor=None))
    mutations = MutationHandler(graph, state)
    decision = AgentDecision(
        action="adjust_learning_rate",
        reason="property rollback probe",
        payload={"learning_rate": mutated_lr},
    )

    snapshot = guard.snapshot_before(decision, graph, state)
    assert snapshot is not None
    snapshot_graph_before = deepcopy(snapshot.graph.snapshot())
    snapshot_state_before = deepcopy(snapshot.state.to_dict())

    mutations.set_learning_rate(mutated_lr)
    graph.get("optimizer").config["schedule"]["steps"].append(999.0)
    state.diagnostics["nested"] = {"post_apply": [True]}
    guard.track(SimpleNamespace(name="property-agent"), decision, graph, state, goal, log, snapshot=snapshot)

    assert snapshot.graph.get("optimizer").config["learning_rate"] == initial_lr
    assert snapshot.graph.get("optimizer").config["schedule"]["steps"] == [initial_lr]
    assert snapshot.state.learning_rate == initial_lr
    assert "nested" not in snapshot.state.diagnostics

    state.step = 2
    state.metrics["loss"] = baseline_loss + regression_delta
    assert guard.review(graph, state, goal, mutations, log) is True

    assert graph.get("optimizer").config["learning_rate"] == initial_lr
    assert graph.get("optimizer").config["schedule"]["steps"] == [initial_lr]
    assert state.learning_rate == initial_lr
    assert "nested" not in state.diagnostics
    assert state.timeline_id != snapshot.state.timeline_id
    assert snapshot.graph.snapshot() == snapshot_graph_before
    assert snapshot.state.to_dict() == snapshot_state_before


@settings(max_examples=12, stateful_step_count=25, deadline=None)
class CheckpointTimelineStateMachine(RuleBasedStateMachine):
    """Random train/save/restore sequences must preserve checkpoint invariants."""

    def __init__(self) -> None:
        super().__init__()
        self._tmp = tempfile.TemporaryDirectory(prefix="wetrain-checkpoint-machine-")
        checkpoint_dir = Path(self._tmp.name) / "checkpoints"
        self.runtime = Runtime(
            step_fn=lambda ctx: {"metrics": {"loss": 1.0}},
            graph=Graph().add_node(GraphNode("optimizer", "optimizer", {"learning_rate": 0.1})),
            goal=Goal(primary_metric="loss", direction="min", target=0.0, max_steps=10_000),
            checkpoint_manager=CheckpointManager(checkpoint_dir),
        )
        self.runtime.state.status = "running"
        self.runtime.state.metrics["loss"] = 1.0
        self.live_step = 0
        self.live_loss = 1.0
        self.live_lr = 0.1
        self.saved: dict[int, tuple[int, float, float]] = {}
        self.timeline_ids = {self.runtime.state.timeline_id}

    def teardown(self) -> None:
        self._tmp.cleanup()

    @rule(step_delta=st.integers(min_value=1, max_value=4), loss=finite, lr=finite)
    def train(self, step_delta: int, loss: float, lr: float) -> None:
        self.live_step += step_delta
        self.live_loss = loss
        self.live_lr = lr
        self.runtime.state.step = self.live_step
        self.runtime.state.metrics["loss"] = loss
        self.runtime.graph.get("optimizer").config["learning_rate"] = lr

    @rule()
    def checkpoint(self) -> None:
        path = self.runtime.save_checkpoint()
        assert path is not None
        self.saved[self.live_step] = (self.live_step, self.live_loss, self.live_lr)

    @rule()
    def restore_latest(self) -> None:
        if not self.saved:
            return
        state_ref = self.runtime.state
        graph_ref = self.runtime.graph
        previous_timeline = self.runtime.state.timeline_id

        assert self.runtime.restore_latest_checkpoint()

        latest_step = max(self.saved)
        expected_step, expected_loss, expected_lr = self.saved[latest_step]
        assert self.runtime.state is state_ref
        assert self.runtime.graph is graph_ref
        assert self.runtime.state.timeline_id != previous_timeline
        assert self.runtime.state.timeline_id not in self.timeline_ids
        self.timeline_ids.add(self.runtime.state.timeline_id)
        assert self.runtime.state.step == expected_step
        assert self.runtime.state.metrics["loss"] == expected_loss
        assert self.runtime.graph.get("optimizer").config["learning_rate"] == expected_lr
        self.live_step = expected_step
        self.live_loss = expected_loss
        self.live_lr = expected_lr

    @invariant()
    def runtime_matches_model(self) -> None:
        assert self.runtime.state.step == self.live_step
        assert self.runtime.state.metrics["loss"] == self.live_loss
        assert self.runtime.graph.get("optimizer").config["learning_rate"] == self.live_lr

    @invariant()
    def snapshots_do_not_serialize_process_local_timeline(self) -> None:
        payload = self.runtime.snapshot()
        assert "timeline_id" not in payload["state"]


TestCheckpointTimelineStateMachine = CheckpointTimelineStateMachine.TestCase
