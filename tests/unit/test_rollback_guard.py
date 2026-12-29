from __future__ import annotations

from types import SimpleNamespace

import pytest

from wetrain import AgentDecision, EventLog, Goal, Graph, GraphNode, MutationHandler, RollbackGuard, RollbackPolicy
from wetrain.core.state import TrainingState
from wetrain.core.state_layers import TypedLayer


def graph() -> Graph:
    return Graph().add_node(GraphNode(name="optimizer", kind="optimizer", config={"learning_rate": 0.1}))


def state() -> TrainingState:
    return TrainingState(
        step=1,
        metrics={"loss": 1.0},
        optimization={"learning_rate": 0.1},
        learning_rate=0.1,
        status="running",
    )


def decision(lr: float = 0.5) -> AgentDecision:
    return AgentDecision(
        action="adjust_learning_rate",
        reason="explore lr",
        payload={"learning_rate": lr},
    )


def test_track_creates_pending_rollback_from_pre_apply_snapshot() -> None:
    runtime_graph = graph()
    training_state = state()
    log = EventLog()
    guard = RollbackGuard(policy=RollbackPolicy(window_steps=1))
    mutation_handler = MutationHandler(runtime_graph, training_state)
    lr_decision = decision()

    snapshot = guard.snapshot_before(lr_decision, runtime_graph, training_state)
    mutation_handler.set_learning_rate(0.5)
    guard.track(
        SimpleNamespace(name="lr-agent"),
        lr_decision,
        runtime_graph,
        training_state,
        Goal(primary_metric="loss", direction="min"),
        log,
        snapshot=snapshot,
    )

    assert len(guard.pending) == 1
    assert guard.pending[0].baseline == 1.0
    assert guard.pending[0].deadline_step == 2
    assert training_state.diagnostics["pending_rollbacks"] == 1
    assert "rollback_watch" in "\n".join(log.timeline())


def test_review_restores_snapshot_when_metric_regresses() -> None:
    runtime_graph = graph()
    training_state = state()
    log = EventLog()
    goal = Goal(primary_metric="loss", direction="min")
    guard = RollbackGuard(policy=RollbackPolicy(window_steps=1, max_regression=0.0))
    mutation_handler = MutationHandler(runtime_graph, training_state)
    lr_decision = decision()

    snapshot = guard.snapshot_before(lr_decision, runtime_graph, training_state)
    mutation_handler.set_learning_rate(0.5)
    guard.track(SimpleNamespace(name="bad-lr-agent"), lr_decision, runtime_graph, training_state, goal, log, snapshot=snapshot)

    training_state.step = 2
    training_state.metrics["loss"] = 2.0
    restored = guard.review(runtime_graph, training_state, goal, mutation_handler, log)

    assert restored is True
    assert guard.pending == []
    assert runtime_graph.get("optimizer").config["learning_rate"] == 0.1
    assert training_state.learning_rate == 0.1
    assert training_state.status == "running"
    assert training_state.diagnostics["rollback"]["action"] == "adjust_learning_rate"
    assert training_state.diagnostics["pending_rollbacks"] == 0
    assert "rollback" in "\n".join(log.timeline())


def test_rollback_discards_watches_from_the_replaced_timeline() -> None:
    runtime_graph = graph()
    training_state = state()
    log = EventLog()
    goal = Goal(primary_metric="loss", direction="min")
    guard = RollbackGuard(policy=RollbackPolicy(window_steps=2))
    mutation_handler = MutationHandler(runtime_graph, training_state)

    first = decision(0.2)
    first_snapshot = guard.snapshot_before(first, runtime_graph, training_state)
    mutation_handler.set_learning_rate(0.2)
    guard.track(
        SimpleNamespace(name="first-lr-agent"),
        first,
        runtime_graph,
        training_state,
        goal,
        log,
        snapshot=first_snapshot,
    )

    training_state.step = 2
    second = decision(0.3)
    second_snapshot = guard.snapshot_before(second, runtime_graph, training_state)
    mutation_handler.set_learning_rate(0.3)
    guard.track(
        SimpleNamespace(name="second-lr-agent"),
        second,
        runtime_graph,
        training_state,
        goal,
        log,
        snapshot=second_snapshot,
    )

    training_state.step = 3
    training_state.metrics["loss"] = 2.0
    assert guard.review(runtime_graph, training_state, goal, mutation_handler, log)
    assert runtime_graph.get("optimizer").config["learning_rate"] == 0.1
    assert guard.pending == []

    training_state.step = 4
    training_state.metrics["loss"] = 2.0
    assert not guard.review(runtime_graph, training_state, goal, mutation_handler, log)

    assert runtime_graph.get("optimizer").config["learning_rate"] == 0.1
    assert guard.pending == []
    assert any(event.kind == "rollback_watch_discarded" for event in log.events)


def test_restore_keeps_training_state_layers_typed() -> None:
    runtime_graph = graph()
    training_state = state()
    log = EventLog()
    goal = Goal(primary_metric="loss", direction="min")
    guard = RollbackGuard(policy=RollbackPolicy(window_steps=1, max_regression=0.0))
    mutation_handler = MutationHandler(runtime_graph, training_state)
    lr_decision = decision()

    snapshot = guard.snapshot_before(lr_decision, runtime_graph, training_state)
    mutation_handler.set_learning_rate(0.5)
    guard.track(SimpleNamespace(name="bad-lr-agent"), lr_decision, runtime_graph, training_state, goal, log, snapshot=snapshot)

    training_state.step = 2
    training_state.metrics["loss"] = 2.0
    assert guard.review(runtime_graph, training_state, goal, mutation_handler, log) is True

    assert isinstance(training_state.metrics, TypedLayer)
    assert isinstance(training_state.optimization, TypedLayer)
    assert isinstance(training_state.representation, TypedLayer)
    assert isinstance(training_state.runtime, TypedLayer)
    assert isinstance(training_state.data, TypedLayer)
    assert isinstance(training_state.diagnostics, TypedLayer)


def test_restore_uses_isolated_graph_and_state_snapshot_copies() -> None:
    runtime_graph = graph()
    training_state = state()
    log = EventLog()
    goal = Goal(primary_metric="loss", direction="min")
    guard = RollbackGuard(policy=RollbackPolicy(window_steps=1, max_regression=0.0))
    mutation_handler = MutationHandler(runtime_graph, training_state)
    lr_decision = decision()

    snapshot = guard.snapshot_before(lr_decision, runtime_graph, training_state)
    assert snapshot is not None
    mutation_handler.set_learning_rate(0.5)
    guard.track(SimpleNamespace(name="bad-lr-agent"), lr_decision, runtime_graph, training_state, goal, log, snapshot=snapshot)
    pending = guard.pending[0]

    training_state.step = 99
    training_state.status = "error"
    training_state.metrics["loss"] = 9.0
    training_state.diagnostics["exception"] = "boom"
    runtime_graph.mutate_node("optimizer", momentum=0.9)

    guard.restore(pending, runtime_graph, training_state, mutation_handler)

    assert runtime_graph.get("optimizer").config == {"learning_rate": 0.1}
    assert training_state.step == snapshot.state.step
    assert training_state.status == snapshot.state.status
    assert training_state.metrics["loss"] == 1.0
    assert "exception" not in training_state.diagnostics
    assert runtime_graph.nodes is not snapshot.graph.nodes
    assert training_state.metrics is not snapshot.state.metrics

    runtime_graph.mutate_node("optimizer", learning_rate=0.3)
    training_state.metrics["loss"] = 3.0

    assert snapshot.graph.get("optimizer").config["learning_rate"] == 0.1
    assert snapshot.state.metrics["loss"] == 1.0


def test_review_clears_pending_when_metric_improves() -> None:
    runtime_graph = graph()
    training_state = state()
    log = EventLog()
    goal = Goal(primary_metric="loss", direction="min")
    guard = RollbackGuard(
        policy=RollbackPolicy(window_steps=1, max_regression=0.0, magnitude_guard_factor=None)
    )
    mutation_handler = MutationHandler(runtime_graph, training_state)
    lr_decision = decision(0.05)

    snapshot = guard.snapshot_before(lr_decision, runtime_graph, training_state)
    mutation_handler.set_learning_rate(0.05)
    guard.track(SimpleNamespace(name="good-lr-agent"), lr_decision, runtime_graph, training_state, goal, log, snapshot=snapshot)

    training_state.step = 2
    training_state.metrics["loss"] = 0.8
    restored = guard.review(runtime_graph, training_state, goal, mutation_handler, log)

    assert restored is False
    assert guard.pending == []
    assert runtime_graph.get("optimizer").config["learning_rate"] == 0.05
    assert training_state.diagnostics["pending_rollbacks"] == 0
    assert "rollback_cleared" in "\n".join(log.timeline())


def test_review_arms_magnitude_watch_after_successful_window() -> None:
    runtime_graph = graph()
    training_state = state()
    log = EventLog()
    goal = Goal(primary_metric="loss", direction="min")
    guard = RollbackGuard(
        policy=RollbackPolicy(window_steps=1, max_regression=0.0, magnitude_guard_factor=10.0)
    )
    mutation_handler = MutationHandler(runtime_graph, training_state)
    lr_decision = decision(0.9)

    snapshot = guard.snapshot_before(lr_decision, runtime_graph, training_state)
    mutation_handler.set_learning_rate(0.9)
    guard.track(
        SimpleNamespace(name="risky-lr-agent"),
        lr_decision,
        runtime_graph,
        training_state,
        goal,
        log,
        snapshot=snapshot,
    )

    # Window deadline: metric still looks better than baseline -> promote, do not clear.
    training_state.step = 2
    training_state.metrics["loss"] = 0.9
    assert guard.review(runtime_graph, training_state, goal, mutation_handler, log) is False
    assert len(guard.pending) == 1
    assert guard.pending[0].watch_mode == "magnitude"
    assert "rollback_magnitude_watch" in "\n".join(log.timeline())

    # Delayed blow-up after the window must still restore the snapshot.
    training_state.step = 5
    training_state.metrics["loss"] = 1e6
    assert guard.review(runtime_graph, training_state, goal, mutation_handler, log) is True
    assert guard.pending == []
    assert runtime_graph.get("optimizer").config["learning_rate"] == 0.1
    assert training_state.learning_rate == 0.1
    assert training_state.diagnostics["rollback"]["watch_mode"] == "magnitude"


def test_persist_watch_keeps_full_regression_rule() -> None:
    runtime_graph = graph()
    training_state = state()
    log = EventLog()
    goal = Goal(primary_metric="loss", direction="min")
    guard = RollbackGuard(
        policy=RollbackPolicy(
            window_steps=1,
            max_regression=0.0,
            persist_watch=True,
            magnitude_guard_factor=None,
        )
    )
    mutation_handler = MutationHandler(runtime_graph, training_state)
    lr_decision = decision(0.5)

    snapshot = guard.snapshot_before(lr_decision, runtime_graph, training_state)
    mutation_handler.set_learning_rate(0.5)
    guard.track(
        SimpleNamespace(name="persist-agent"),
        lr_decision,
        runtime_graph,
        training_state,
        goal,
        log,
        snapshot=snapshot,
    )

    training_state.step = 2
    training_state.metrics["loss"] = 0.8
    assert guard.review(runtime_graph, training_state, goal, mutation_handler, log) is False
    assert len(guard.pending) == 1
    assert guard.pending[0].watch_mode == "persist"
    assert "rollback_persist_watch" in "\n".join(log.timeline())

    training_state.step = 4
    training_state.metrics["loss"] = 1.2  # mild regression vs baseline 1.0
    assert guard.review(runtime_graph, training_state, goal, mutation_handler, log) is True
    assert runtime_graph.get("optimizer").config["learning_rate"] == 0.1


def test_no_policy_is_no_op() -> None:
    runtime_graph = graph()
    training_state = state()
    log = EventLog()
    guard = RollbackGuard()
    mutation_handler = MutationHandler(runtime_graph, training_state)

    assert guard.snapshot_before(decision(), runtime_graph, training_state) is None
    guard.track(SimpleNamespace(name="agent"), decision(), runtime_graph, training_state, Goal(), log)
    assert guard.pending == []
    assert guard.review(runtime_graph, training_state, Goal(), mutation_handler, log) is False


def test_restore_failure_does_not_claim_successful_rollback(monkeypatch: pytest.MonkeyPatch) -> None:
    runtime_graph = graph()
    training_state = state()
    log = EventLog()
    goal = Goal(primary_metric="loss", direction="min")
    guard = RollbackGuard(policy=RollbackPolicy(window_steps=1, max_regression=0.0, magnitude_guard_factor=None))
    mutation_handler = MutationHandler(runtime_graph, training_state)
    lr_decision = decision()

    snapshot = guard.snapshot_before(lr_decision, runtime_graph, training_state)
    mutation_handler.set_learning_rate(0.5)
    guard.track(
        SimpleNamespace(name="bad-lr-agent"),
        lr_decision,
        runtime_graph,
        training_state,
        goal,
        log,
        snapshot=snapshot,
    )

    def _failing_restore(*_args, **_kwargs) -> bool:
        training_state.diagnostics["rollback_restore_error"] = "RuntimeError('corrupt snapshot')"
        return False

    monkeypatch.setattr(guard, "restore", _failing_restore)
    training_state.step = 2
    training_state.metrics["loss"] = 2.0
    assert guard.review(runtime_graph, training_state, goal, mutation_handler, log) is False
    assert runtime_graph.get("optimizer").config["learning_rate"] == 0.5
    assert "rollback_restore_failed" in "\n".join(log.timeline())
    assert len(guard.pending) == 1
