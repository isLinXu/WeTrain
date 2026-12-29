from __future__ import annotations

from wetrain import (
    AdaptiveLRAgent,
    GradientExplosionGuard,
    Graph,
    LossSpikeRollbackAgent,
    RewardCollapseRollbackAgent,
    TrainingState,
)


def _mixed_history_state(
    metric_name: str,
    metric_values: list[float],
    secondary_values: list[float],
    alias_values: list[float],
) -> TrainingState:
    state = TrainingState(
        metrics={metric_name: metric_values[-1]},
        optimization={metric_name: secondary_values[-1]},
        learning_rate=0.1,
        step=len(metric_values),
        diagnostics={"can_recover": True},
        history={
            metric_name: list(enumerate(alias_values, 1)),
            f"metrics.{metric_name}": list(enumerate(metric_values, 1)),
            f"optimization.{metric_name}": list(enumerate(secondary_values, 1)),
        },
    )
    return state


def test_metric_history_prefers_primary_layer_for_adaptive_lr() -> None:
    state = _mixed_history_state("loss", [3.0, 2.0, 1.0], [10.0, 10.0, 10.0], [10.0, 10.0, 10.0])

    decision = AdaptiveLRAgent(patience=2, metric="loss").decide(Graph(), state)

    assert state.metric_history("loss") == [(1, 3.0), (2, 2.0), (3, 1.0)]
    assert state.query("loss", aggregation="last") == 1.0
    assert decision is None


def test_adaptive_lr_still_acts_on_primary_plateau_despite_secondary_trend() -> None:
    state = _mixed_history_state("loss", [3.0, 3.0, 3.0], [10.0, 5.0, 1.0], [10.0, 5.0, 1.0])

    decision = AdaptiveLRAgent(patience=2, metric="loss").decide(Graph(), state)

    assert decision is not None
    assert decision.action == "adjust_learning_rate"
    assert decision.payload["learning_rate"] == 0.05


def test_reward_rollback_uses_primary_reward_history() -> None:
    state = _mixed_history_state("reward", [1.0, 2.0], [10.0, 0.0], [10.0, 0.0])
    agent = RewardCollapseRollbackAgent(metric="reward", max_drop=0.5, relative=False, min_steps=2)

    decision = agent.decide(Graph(), state)

    assert state.metric_history("reward") == [(1, 1.0), (2, 2.0)]
    assert decision is None


def test_reward_rollback_still_detects_primary_reward_collapse() -> None:
    state = _mixed_history_state("reward", [2.0, 0.0], [1.0, 10.0], [1.0, 10.0])
    agent = RewardCollapseRollbackAgent(metric="reward", max_drop=0.5, relative=False, min_steps=2)

    decision = agent.decide(Graph(), state)

    assert decision is not None
    assert decision.action == "restore_checkpoint"


def test_ambiguous_legacy_alias_is_not_used_when_current_source_history_is_missing() -> None:
    state = TrainingState(
        metrics={"reward": 1.0},
        optimization={"reward": 2.0},
        history={"reward": [(1, 10.0)], "optimization.reward": [(1, 10.0)]},
    )

    assert state.metric_history("reward") is None
    assert state.query("reward", aggregation="last") is None
    assert state.query("optimization.reward", aggregation="last") == 10.0


def test_gradient_guard_uses_current_source_history_for_trend_and_latest_value() -> None:
    state = _mixed_history_state("gradient_norm", [1.0, 1.0], [1.0, 10.0], [1.0, 10.0])
    state.learning_rate = 0.1

    decision = GradientExplosionGuard(max_trend=2.0, window=2, min_gradient_norm=2.0).decide(Graph(), state)

    assert decision is None


def test_loss_spike_rollback_ignores_ambiguous_secondary_history() -> None:
    state = _mixed_history_state("loss", [3.0, 2.0], [1.0, 10.0], [1.0, 10.0])
    agent = LossSpikeRollbackAgent(metric="loss", spike_threshold=1.0, min_steps=2)

    decision = agent.decide(Graph(), state)

    assert state.metric_history("loss") == [(1, 3.0), (2, 2.0)]
    assert decision is None


def test_outcome_sampling_does_not_use_an_ambiguous_legacy_alias() -> None:
    from wetrain.memory.outcome import OutcomeEvaluator

    state = TrainingState(
        metrics={"loss": 2.0},
        optimization={"loss": 10.0},
        history={"loss": [(1, 10.0)], "optimization.loss": [(1, 10.0)]},
    )

    assert OutcomeEvaluator()._points(state, "loss") == []
