from __future__ import annotations

from typing import Any

import pytest

from wetrain import (
    Graph,
    GraphNode,
    PlateauLRDecayAgent,
    TrainingState,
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


def graph() -> Graph:
    return Graph().add_node(
        GraphNode(name="optimizer", kind="optimizer", config={"learning_rate": 0.1})
    )


def state(step: int, loss: float, lr: float = 0.1, **updates: Any) -> TrainingState:
    training_state = TrainingState(
        step=step,
        status="running",
        metrics={"loss": loss},
        optimization={"learning_rate": lr},
        learning_rate=lr,
    )
    for key, value in updates.items():
        setattr(training_state, key, value)
    return training_state


def _feed(agent: PlateauLRDecayAgent, steps: list[tuple[int, float]], lr: float = 0.1):
    """Replay (step, loss) pairs; return the decision at the last step."""
    decision = None
    for step, loss in steps:
        st = state(step=step, loss=loss, lr=lr)
        agent.observe(st)
        decision = agent.decide(graph(), st)
        if decision is not None and decision.action == "adjust_learning_rate":
            lr = decision.payload["learning_rate"]
    return decision


# --- construction validation ---


def test_invalid_direction_raises() -> None:
    with pytest.raises(ValueError):
        PlateauLRDecayAgent(direction="sideways")


def test_invalid_patience_raises() -> None:
    with pytest.raises(ValueError):
        PlateauLRDecayAgent(patience=0)


def test_invalid_factor_raises() -> None:
    with pytest.raises(ValueError):
        PlateauLRDecayAgent(factor=1.0)
    with pytest.raises(ValueError):
        PlateauLRDecayAgent(factor=0.0)


def test_negative_min_lr_raises() -> None:
    with pytest.raises(ValueError):
        PlateauLRDecayAgent(min_lr=-1.0)


# --- core behavior ---


def test_decays_lr_after_plateau() -> None:
    agent = PlateauLRDecayAgent(patience=3, factor=0.5)
    # best at step 1 (loss 1.0); steps 2,3,4 no improvement -> stall=3 at step 4
    decision = _feed(agent, [(1, 1.0), (2, 1.0), (3, 1.0), (4, 1.0)])
    assert decision is not None
    assert decision.action == "adjust_learning_rate"
    assert decision.payload["learning_rate"] == pytest.approx(0.05)
    assert decision.payload["previous_learning_rate"] == pytest.approx(0.1)


def test_no_decay_while_improving() -> None:
    agent = PlateauLRDecayAgent(patience=2, factor=0.5)
    decision = _feed(agent, [(1, 1.0), (2, 0.9), (3, 0.8), (4, 0.7)])
    assert decision is None


def test_no_decay_before_patience() -> None:
    agent = PlateauLRDecayAgent(patience=5, factor=0.5)
    decision = _feed(agent, [(1, 1.0), (2, 1.0), (3, 1.0)])
    assert decision is None


def test_min_delta_tolerance_counts_as_plateau() -> None:
    # tiny improvements below min_delta should NOT reset patience
    agent = PlateauLRDecayAgent(patience=3, factor=0.5, min_delta=0.01)
    decision = _feed(agent, [(1, 1.0), (2, 0.999), (3, 0.998), (4, 0.997)])
    assert decision is not None
    assert decision.action == "adjust_learning_rate"


def test_min_lr_clamps_decay() -> None:
    agent = PlateauLRDecayAgent(patience=2, factor=0.5, min_lr=0.08)
    st = state(step=10, loss=1.0, lr=0.1)
    agent.observe(state(step=1, loss=1.0, lr=0.1))
    decision = agent.decide(graph(), st)
    assert decision is not None
    # 0.1 * 0.5 = 0.05 < 0.08 -> clamped to 0.08
    assert decision.payload["learning_rate"] == pytest.approx(0.08)


def test_no_decay_when_already_at_min_lr() -> None:
    agent = PlateauLRDecayAgent(patience=2, factor=0.5, min_lr=0.1)
    agent.observe(state(step=1, loss=1.0, lr=0.1))
    decision = agent.decide(graph(), state(step=10, loss=1.0, lr=0.1))
    assert decision is None


def test_min_steps_gate() -> None:
    agent = PlateauLRDecayAgent(patience=2, factor=0.5, min_steps=20)
    decision = _feed(agent, [(1, 1.0), (2, 1.0), (3, 1.0), (4, 1.0), (5, 1.0)])
    assert decision is None


def test_direction_max() -> None:
    # for accuracy-style metrics, higher is better; plateau when it stops rising
    agent = PlateauLRDecayAgent(metric="loss", direction="max", patience=3, factor=0.5)
    decision = _feed(agent, [(1, 0.5), (2, 0.5), (3, 0.5), (4, 0.5)])
    assert decision is not None
    assert decision.action == "adjust_learning_rate"


def test_nan_metric_is_ignored_by_observe() -> None:
    agent = PlateauLRDecayAgent(patience=2, factor=0.5)
    # NaN should not set a best value; with no best, decide returns None
    agent.observe(state(step=1, loss=float("nan"), lr=0.1))
    decision = agent.decide(graph(), state(step=5, loss=1.0, lr=0.1))
    assert decision is None


def test_cooldown_blocks_back_to_back_decay() -> None:
    agent = PlateauLRDecayAgent(patience=2, factor=0.5, cooldown_steps=3)
    # First decay at step 3
    agent.observe(state(step=1, loss=1.0, lr=0.1))
    d1 = agent.decide(graph(), state(step=3, loss=1.0, lr=0.1))
    assert d1 is not None
    mut = FakeMutations(state(step=3, loss=1.0, lr=0.1))
    agent.apply(graph(), mut, d1)
    # Step 4 is within cooldown (3 steps) -> no decay
    d2 = agent.decide(graph(), state(step=4, loss=1.0, lr=0.05))
    assert d2 is None


def test_multiple_decays_over_time() -> None:
    agent = PlateauLRDecayAgent(patience=2, factor=0.5)
    lr = 0.1
    decays = []
    for step in range(1, 12):
        st = state(step=step, loss=1.0, lr=lr)
        agent.observe(st)
        decision = agent.decide(graph(), st)
        if decision is not None:
            mut = FakeMutations(st)
            agent.apply(graph(), mut, decision)
            lr = decision.payload["learning_rate"]
            decays.append((step, lr))
    assert agent.decay_count >= 2
    # learning rate strictly decreases across decays
    lrs = [lr for _, lr in decays]
    assert lrs == sorted(lrs, reverse=True)


def test_apply_records_diagnostics() -> None:
    agent = PlateauLRDecayAgent(patience=2, factor=0.5)
    st = state(step=5, loss=1.0, lr=0.1)
    agent.observe(state(step=1, loss=1.0, lr=0.1))
    decision = agent.decide(graph(), st)
    assert decision is not None
    mut = FakeMutations(st)
    agent.apply(graph(), mut, decision)
    assert mut.learning_rates == [pytest.approx(0.05)]
    assert mut.state.diagnostics["plateau_lr_decay_count"] == 1
    assert mut.state.diagnostics["plateau_lr_decay"]["metric"] == "loss"


def test_plan_contains_config() -> None:
    from wetrain import Goal

    agent = PlateauLRDecayAgent(patience=4, factor=0.3, min_lr=1e-5)
    plan = agent.plan(Goal(primary_metric="loss", direction="min", target=0.0, max_steps=10))
    assert plan["agent"] == "plateau-lr-decay-agent"
    assert plan["patience"] == 4
    assert plan["factor"] == 0.3
    assert "adjust_learning_rate" in plan["actions"]
