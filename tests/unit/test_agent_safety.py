from __future__ import annotations

from typing import Any

import pytest

from wetrain import (
    EarlyStoppingAgent,
    Experiment,
    GradientHealthAgent,
    Graph,
    GraphNode,
    TrainingState,
    WarmupLRAgent,
)


class FakeMutations:
    def __init__(self, state: TrainingState) -> None:
        self.state = state
        self.learning_rates: list[float] = []

    def set_learning_rate(self, value: float) -> None:
        self.learning_rates.append(value)
        self.state.learning_rate = value
        self.state.optimization["learning_rate"] = value

    def set_diagnostic(self, name: str, value: Any) -> None:
        self.state.diagnostics[name] = value

    def request_stop(self, reason: str, *, status: str = "stopped", diagnostics: dict | None = None) -> None:
        self.state.status = status
        self.state.diagnostics["early_stopped"] = status == "max_steps_reached"
        self.state.diagnostics["early_stop_reason"] = reason
        self.state.diagnostics.update(diagnostics or {})


def graph() -> Graph:
    return Graph().add_node(GraphNode(name="optimizer", kind="optimizer", config={"learning_rate": 0.1}))


def state(**updates: Any) -> TrainingState:
    training_state = TrainingState(
        step=1,
        status="running",
        metrics={"loss": 1.0, "gradient_norm": 1.0},
        optimization={"learning_rate": 0.1},
        learning_rate=0.1,
    )
    for key, value in updates.items():
        setattr(training_state, key, value)
    return training_state


def test_warmup_lr_agent_ramps_learning_rate() -> None:
    training_state = state(step=1)
    agent = WarmupLRAgent(warmup_steps=4, start_lr=0.01, target_lr=0.1)

    decision = agent.decide(graph(), training_state)

    assert decision is not None
    assert decision.action == "adjust_learning_rate"
    assert decision.payload["learning_rate"] == 0.0325

    mutations = FakeMutations(training_state)
    agent.apply(graph(), mutations, decision)

    assert mutations.learning_rates == [0.0325]
    assert training_state.diagnostics["lr_warmup_active"] is True


def test_warmup_without_explicit_target_anchors_initial_lr() -> None:
    agent = WarmupLRAgent(warmup_steps=4, start_lr=0.01)
    initial = state(step=1, learning_rate=0.1)
    agent.observe(initial)

    changed = state(step=2, learning_rate=0.02)
    agent.observe(changed)
    decision = agent.decide(graph(), changed)

    assert decision is not None
    assert decision.payload["learning_rate"] == pytest.approx(0.055)


def test_early_stopping_resets_patience_after_learning_rate_change() -> None:
    agent = EarlyStoppingAgent(metric="loss", patience=2, reset_on_lr_decay=True)
    first = state(step=1, metrics={"loss": 1.0}, learning_rate=0.1)
    agent.observe(first)
    stalled = state(step=2, metrics={"loss": 1.0}, learning_rate=0.1)
    agent.observe(stalled)
    changed_lr = state(step=3, metrics={"loss": 1.0}, learning_rate=0.05)
    agent.observe(changed_lr)

    assert agent.decide(graph(), changed_lr) is None
    after_window = state(step=5, metrics={"loss": 1.0}, learning_rate=0.05)
    agent.observe(after_window)
    assert agent.decide(graph(), after_window) is not None


def test_early_stopping_can_keep_original_patience_behavior() -> None:
    agent = EarlyStoppingAgent(metric="loss", patience=2, reset_on_lr_decay=False)
    agent.observe(state(step=1, metrics={"loss": 1.0}, learning_rate=0.1))
    agent.observe(state(step=2, metrics={"loss": 1.0}, learning_rate=0.1))
    changed_lr = state(step=3, metrics={"loss": 1.0}, learning_rate=0.05)
    agent.observe(changed_lr)

    assert agent.decide(graph(), changed_lr) is not None


def test_gradient_health_agent_reduces_lr_for_large_gradient_norm() -> None:
    training_state = state(metrics={"loss": 1.0, "gradient_norm": 99.0})
    agent = GradientHealthAgent(max_gradient_norm=10.0, reduce_factor=0.25)

    decision = agent.decide(graph(), training_state)

    assert decision is not None
    assert decision.action == "adjust_learning_rate"
    assert decision.payload["learning_rate"] == 0.025


def test_gradient_health_agent_ignores_healthy_gradient_norm() -> None:
    training_state = state(metrics={"loss": 1.0, "gradient_norm": 2.0})
    agent = GradientHealthAgent(max_gradient_norm=10.0)

    assert agent.decide(graph(), training_state) is None


def test_early_stopping_agent_marks_run_as_max_steps_reached() -> None:
    training_state = state(step=1, metrics={"loss": 1.0})
    agent = EarlyStoppingAgent(metric="loss", patience=1)

    agent.observe(training_state)
    training_state.step = 2
    training_state.metrics["loss"] = 1.0
    agent.observe(training_state)
    decision = agent.decide(graph(), training_state)

    assert decision is not None
    assert decision.action == "stop_training"

    agent.apply(graph(), FakeMutations(training_state), decision)

    assert training_state.status == "max_steps_reached"
    assert training_state.diagnostics["early_stopped"] is True
    assert training_state.diagnostics["early_stop"]["best_value"] == 1.0


def test_training_loop_stops_when_early_stopping_agent_requests_stop(tmp_path) -> None:
    calls = {"count": 0}

    def step_fn(ctx):  # noqa: ANN001
        calls["count"] += 1
        return {"metrics": {"loss": 1.0}}

    result = (
        Experiment("early-stop-loop")
        .model("model")
        .optimizer("sgd", learning_rate=0.1)
        .goal(primary_metric="loss", direction="min", target=0.0, max_steps=8)
        .agent(EarlyStoppingAgent(metric="loss", patience=1))
        .artifacts(tmp_path)
        .runtime(step_fn)
        .run()
    )

    assert calls["count"] == 2
    assert result.state.status == "max_steps_reached"
    assert result.state.diagnostics["early_stopped"] is True
