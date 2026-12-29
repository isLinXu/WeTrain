from __future__ import annotations

from wetrain import (
    AdaptiveLRAgent,
    Goal,
    GradientExplosionGuard,
    Graph,
    GraphNode,
    LossSpikeRollbackAgent,
    TrainingState,
)


class FakeMutations:
    def __init__(self, state: TrainingState, *, can_restore: bool = True) -> None:
        self.state = state
        self.learning_rates: list[float] = []
        self.can_restore = can_restore
        self.restore_calls = 0

    def set_learning_rate(self, value: float) -> None:
        self.learning_rates.append(value)
        self.state.learning_rate = value

    def restore_latest_checkpoint(self) -> bool:
        self.restore_calls += 1
        return self.can_restore

    def mark_recovered(self) -> None:
        self.state.status = "running"

    def set_diagnostic(self, name: str, value) -> None:
        self.state.diagnostics[name] = value


def _graph() -> Graph:
    return Graph().add_node(GraphNode(name="optimizer", kind="optimizer", config={"learning_rate": 0.1}))


def _state_with_metric_history(
    metric: str,
    values: list[float],
    *,
    learning_rate: float = 0.1,
    layer: str = "metrics",
) -> TrainingState:
    state = TrainingState(status="running", learning_rate=learning_rate)
    for step, value in enumerate(values, start=1):
        state.step = step
        getattr(state, layer)[metric] = value
        state.learning_rate = learning_rate
        state.record_history(step)
    return state


# --- AdaptiveLRAgent (trend based) -----------------------------------------


def test_adaptive_lr_reduces_on_flat_trend_from_history() -> None:
    state = _state_with_metric_history("loss", [1.0, 0.9999, 0.9998, 0.9997])
    agent = AdaptiveLRAgent(patience=3, reduce_factor=0.5, min_delta=0.01)

    decision = agent.decide(_graph(), state)

    assert decision is not None
    assert decision.action == "adjust_learning_rate"
    assert decision.payload["learning_rate"] == 0.05


def test_adaptive_lr_keeps_lr_while_metric_improves_steeply() -> None:
    state = _state_with_metric_history("loss", [1.0, 0.8, 0.6, 0.4])
    agent = AdaptiveLRAgent(patience=3, reduce_factor=0.5, min_delta=0.01)

    assert agent.decide(_graph(), state) is None


def test_adaptive_lr_falls_back_to_observe_buffer_without_history() -> None:
    agent = AdaptiveLRAgent(patience=1, reduce_factor=0.5, min_delta=0.01)
    # Independent snapshots with empty history (sandbox-style previews).
    first = TrainingState(step=1, status="running", metrics={"loss": 1.0}, learning_rate=0.1)
    second = TrainingState(step=2, status="running", metrics={"loss": 0.995}, learning_rate=0.1)

    agent.observe(first)
    assert agent.decide(_graph(), first) is None  # only one sample so far
    agent.observe(second)
    decision = agent.decide(_graph(), second)

    assert decision is not None
    assert decision.payload["learning_rate"] == 0.05


def test_adaptive_lr_respects_min_lr() -> None:
    state = _state_with_metric_history("loss", [1.0, 1.0, 1.0, 1.0], learning_rate=1e-5)
    agent = AdaptiveLRAgent(patience=3, min_lr=1e-5)

    assert agent.decide(_graph(), state) is None


def test_adaptive_lr_can_follow_goal_metric_and_direction() -> None:
    state = _state_with_metric_history("reward", [0.3, 0.2, 0.1])
    goal = Goal(primary_metric="reward", direction="max")
    agent = AdaptiveLRAgent(
        patience=2,
        reduce_factor=0.5,
        min_delta=0.0,
        metric=None,
        direction=None,
        window=3,
    )

    plan = agent.plan(goal)
    decision = agent.decide_with_goal(_graph(), state, goal)

    assert plan["metric"] == "reward"
    assert plan["direction"] == "max"
    assert decision is not None
    assert decision.payload["learning_rate"] == 0.05
    assert "reward trend" in decision.reason


def test_adaptive_lr_explicit_metric_and_direction_override_goal() -> None:
    state = _state_with_metric_history("loss", [1.0, 0.8, 0.6])
    state.metrics["reward"] = 0.1
    goal = Goal(primary_metric="reward", direction="max")
    agent = AdaptiveLRAgent(metric="loss", direction="min", patience=2, window=3)

    plan = agent.plan(goal)
    decision = agent.decide_with_goal(_graph(), state, goal)

    assert plan["metric"] == "loss"
    assert plan["direction"] == "min"
    assert decision is None


def test_adaptive_lr_ignores_non_finite_current_goal_metric() -> None:
    state = _state_with_metric_history("reward", [0.1, 0.2, float("nan")])
    goal = Goal(primary_metric="reward", direction="max")
    agent = AdaptiveLRAgent(metric=None, direction=None, patience=2, window=3)

    agent.observe_with_goal(state, goal)
    decision = agent.decide_with_goal(_graph(), state, goal)

    assert decision is None
    assert agent._recent_losses == []


# --- GradientExplosionGuard -------------------------------------------------


def test_gradient_explosion_guard_reduces_lr_on_rising_trend() -> None:
    state = _state_with_metric_history("gradient_norm", [1.0, 4.0, 9.0])
    agent = GradientExplosionGuard(max_trend=1.0, window=3, reduce_factor=0.5, cooldown_steps=0)

    decision = agent.decide(_graph(), state)

    assert decision is not None
    assert decision.action == "adjust_learning_rate"
    assert decision.payload["learning_rate"] == 0.05
    assert decision.payload["gradient_norm_trend"] == 4.0


def test_gradient_explosion_guard_ignores_stable_trend() -> None:
    state = _state_with_metric_history("gradient_norm", [2.0, 2.0, 2.0])
    agent = GradientExplosionGuard(max_trend=1.0, window=3)

    assert agent.decide(_graph(), state) is None


def test_gradient_explosion_guard_respects_min_gradient_norm_floor() -> None:
    # Rising but tiny magnitudes should be ignored when a floor is configured.
    state = _state_with_metric_history("gradient_norm", [0.1, 0.5, 1.1])
    agent = GradientExplosionGuard(max_trend=0.1, window=3, min_gradient_norm=5.0)

    assert agent.decide(_graph(), state) is None


# --- LossSpikeRollbackAgent -------------------------------------------------


def test_loss_spike_rollback_restores_checkpoint_on_spike() -> None:
    state = _state_with_metric_history("loss", [0.5, 0.5, 2.5])
    state.diagnostics["can_recover"] = True
    agent = LossSpikeRollbackAgent(spike_threshold=1.0, cooldown_steps=0)

    decision = agent.decide(_graph(), state)

    assert decision is not None
    assert decision.action == "restore_checkpoint"

    mutations = FakeMutations(state)
    agent.apply(_graph(), mutations, decision)

    assert mutations.restore_calls == 1
    assert state.status == "running"
    assert state.diagnostics["loss_spike_rollback"]["latest"] == 2.5


def test_loss_spike_rollback_ignores_normal_fluctuation() -> None:
    state = _state_with_metric_history("loss", [0.5, 0.5, 0.6])
    state.diagnostics["can_recover"] = True
    agent = LossSpikeRollbackAgent(spike_threshold=1.0)

    assert agent.decide(_graph(), state) is None


def test_loss_spike_rollback_triggers_on_non_finite_loss() -> None:
    state = _state_with_metric_history("loss", [0.5, 0.5, float("inf")])
    state.diagnostics["can_recover"] = True
    agent = LossSpikeRollbackAgent(spike_threshold=1000.0, cooldown_steps=0)

    decision = agent.decide(_graph(), state)

    assert decision is not None
    assert decision.action == "restore_checkpoint"


def test_loss_spike_rollback_skipped_when_recovery_unavailable() -> None:
    state = _state_with_metric_history("loss", [0.5, 0.5, 2.5])
    state.diagnostics["can_recover"] = False
    agent = LossSpikeRollbackAgent(spike_threshold=1.0)

    assert agent.decide(_graph(), state) is None
