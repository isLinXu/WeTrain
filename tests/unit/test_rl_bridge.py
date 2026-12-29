"""Unit tests for the RL training bridge."""
from __future__ import annotations

import pytest

from wetrain import (
    AdaptiveLRAgent,
    EarlyStoppingAgent,
    EntropyCollapseAgent,
    Experiment,
    Goal,
    InterventionPolicy,
    InterventionRule,
    KLDivergenceGuard,
    RewardCollapseRollbackAgent,
    RLStepMetrics,
    RLTrainingBridge,
)


def _build_rl_bridge(**overrides) -> RLTrainingBridge:
    """Build a minimal RLTrainingBridge for testing."""
    builder = (
        Experiment("rl-bridge-test")
        .model("policy", weight=0.0)
        .optimizer("adam", learning_rate=0.001)
        .goal(primary_metric="loss", direction="min", target=0.01, max_steps=50)
        .interventions(InterventionPolicy.rl_stability(cooldown_steps=0).merge(
            InterventionPolicy(rules={"restore_checkpoint": InterventionRule(max_calls=4)})
        ))
    )
    artifacts = overrides.pop("artifacts", None)
    if artifacts is not None:
        builder = builder.artifacts(artifacts)
    for agent in overrides.pop("agents", []):
        builder = builder.agent(agent)
    return builder.bridge(cls=RLTrainingBridge, **overrides)


class TestRLStepMetrics:
    def test_to_metrics_includes_all_set_fields(self) -> None:
        m = RLStepMetrics(reward=1.0, kl_divergence=0.05, entropy=0.3, loss=0.5)
        result = m.to_metrics()
        assert result["reward"] == 1.0
        assert result["kl_divergence"] == 0.05
        assert result["entropy"] == 0.3
        assert result["loss"] == 0.5
        assert "policy_loss" not in result

    def test_to_metrics_omits_none_fields(self) -> None:
        m = RLStepMetrics(reward=1.0)
        result = m.to_metrics()
        assert "kl_divergence" not in result
        assert "entropy" not in result

    def test_to_optimization_includes_lr(self) -> None:
        m = RLStepMetrics(learning_rate=0.001)
        result = m.to_optimization()
        assert result["learning_rate"] == 0.001

    def test_to_optimization_omits_none(self) -> None:
        m = RLStepMetrics()
        assert m.to_optimization() == {}

    def test_all_fields(self) -> None:
        m = RLStepMetrics(
            reward=1.0,
            kl_divergence=0.05,
            entropy=0.3,
            loss=0.5,
            policy_loss=0.3,
            value_loss=0.2,
            learning_rate=0.001,
            clip_ratio=0.1,
            advantage_mean=0.5,
        )
        metrics = m.to_metrics()
        assert len(metrics) == 8  # reward + kl + entropy + loss + policy_loss + valueLoss + clip_ratio + advantage
        opt = m.to_optimization()
        assert opt["learning_rate"] == 0.001


class TestRLTrainingBridge:
    def test_observe_rl_step_with_kwargs(self) -> None:
        bridge = _build_rl_bridge()
        result = bridge.observe_rl_step(
            step=1,
            reward=1.0,
            kl_divergence=0.05,
            entropy=0.3,
            loss=0.5,
            learning_rate=0.001,
        )
        assert result.primary_metric == pytest.approx(0.5)
        assert not result.should_stop
        assert bridge.state.metric("reward") == pytest.approx(1.0)
        assert bridge.state.metric("kl_divergence") == pytest.approx(0.05)
        assert bridge.state.metric("entropy") == pytest.approx(0.3)

    def test_observe_rl_step_with_metrics_object(self) -> None:
        bridge = _build_rl_bridge()
        rl_metrics = RLStepMetrics(reward=1.0, kl_divergence=0.05, entropy=0.3, loss=0.5)
        result = bridge.observe_rl_step(rl_metrics=rl_metrics, step=1)
        assert result.primary_metric == pytest.approx(0.5)
        assert bridge.state.metric("reward") == pytest.approx(1.0)

    def test_observe_rl_step_with_prefix(self) -> None:
        bridge = _build_rl_bridge(rl_metric_prefix="rl_")
        bridge.observe_rl_step(
            step=1,
            reward=1.0,
            kl_divergence=0.05,
            entropy=0.3,
            loss=0.5,
        )
        assert bridge.state.metric("rl_reward") == pytest.approx(1.0)
        assert bridge.state.metric("rl_kl_divergence") == pytest.approx(0.05)
        # Unprefixed should not exist
        assert bridge.state.metric("reward") is None

    def test_rl_metric_with_prefix(self) -> None:
        bridge = _build_rl_bridge(rl_metric_prefix="rl_")
        bridge.observe_rl_step(step=1, reward=1.0, loss=0.5)
        assert bridge.rl_metric("reward") == pytest.approx(1.0)

    def test_rl_metric_without_prefix(self) -> None:
        bridge = _build_rl_bridge()
        bridge.observe_rl_step(step=1, reward=1.0, loss=0.5)
        assert bridge.rl_metric("reward") == pytest.approx(1.0)

    def test_extra_metrics_merged(self) -> None:
        bridge = _build_rl_bridge()
        bridge.observe_rl_step(
            step=1,
            reward=1.0,
            loss=0.5,
            extra_metrics={"custom_score": 42.0},
        )
        assert bridge.state.metric("custom_score") == pytest.approx(42.0)

    def test_extra_diagnostics_merged(self) -> None:
        bridge = _build_rl_bridge()
        bridge.observe_rl_step(
            step=1,
            reward=1.0,
            loss=0.5,
            extra_diagnostics={"batch_size": 32},
        )
        assert bridge.state.diagnostics.get("batch_size") == 32

    def test_agents_run_on_observe_rl_step(self) -> None:
        bridge = _build_rl_bridge(agents=[AdaptiveLRAgent()])
        result = bridge.observe_rl_step(
            step=1,
            reward=1.0,
            loss=0.5,
            learning_rate=0.001,
        )
        # Agent should have been invoked
        assert result.state.step == 1

    def test_should_stop_on_goal_reached(self) -> None:
        bridge = _build_rl_bridge()
        # Push loss below target
        result = bridge.observe_rl_step(step=1, reward=1.0, loss=0.005)
        assert result.should_stop
        assert result.goal_reached

    def test_should_stop_on_max_steps(self) -> None:
        bridge = _build_rl_bridge()
        for step in range(1, 51):
            result = bridge.observe_rl_step(step=step, reward=1.0, loss=0.5)
        assert result.should_stop
        assert result.max_steps_reached

    def test_finish_returns_result(self) -> None:
        bridge = _build_rl_bridge()
        bridge.observe_rl_step(step=1, reward=1.0, loss=0.5)
        final = bridge.finish()
        assert final.state.status in {"max_steps_reached", "goal_reached", "running"}

    def test_kl_divergence_guard_integration(self) -> None:
        bridge = _build_rl_bridge(agents=[KLDivergenceGuard(max_kl=0.1, reduce_factor=0.5)])
        # Step 1: KL within bounds
        bridge.observe_rl_step(step=1, reward=1.0, kl_divergence=0.05, loss=0.5)
        # Step 2: KL exceeds threshold
        bridge.observe_rl_step(step=2, reward=1.0, kl_divergence=0.25, loss=0.5)
        # Agent should have reduced LR
        assert bridge.state.learning_rate is not None
        assert bridge.state.learning_rate < 0.001

    def test_entropy_collapse_agent_integration(self) -> None:
        bridge = _build_rl_bridge(agents=[EntropyCollapseAgent(min_entropy=0.1)])
        # Step 1: healthy entropy
        bridge.observe_rl_step(step=1, reward=1.0, entropy=0.3, loss=0.5)
        # Step 2: entropy collapses
        bridge.observe_rl_step(step=2, reward=1.0, entropy=0.005, loss=0.5)
        # Agent should have acted
        assert "entropy_collapse_action" in bridge.state.diagnostics

    def test_reward_collapse_rollback_agent_integration(self, tmp_path) -> None:
        bridge = _build_rl_bridge(
            agents=[RewardCollapseRollbackAgent(max_drop=0.3, relative=False, cooldown_steps=0)],
            artifacts=tmp_path,
        )
        # Step 1: normal reward
        bridge.observe_rl_step(step=1, reward=1.0, loss=0.5)
        # Step 2: reward collapses — need can_recover for rollback agent
        bridge.state.diagnostics["can_recover"] = True
        bridge.observe_rl_step(step=2, reward=0.2, loss=0.5)
        # Agent should have triggered rollback
        assert "reward_collapse_rollback" in bridge.state.diagnostics

    def test_multiple_rl_agents_together(self) -> None:
        bridge = _build_rl_bridge(agents=[
            KLDivergenceGuard(max_kl=0.1, reduce_factor=0.5),
            EntropyCollapseAgent(min_entropy=0.1),
            EarlyStoppingAgent(metric="loss", patience=10),
        ])
        for step in range(1, 10):
            bridge.observe_rl_step(
                step=step,
                reward=1.0,
                kl_divergence=0.05,
                entropy=0.3,
                loss=0.5,
            )
        # All agents should have been invoked without errors
        assert bridge.state.step == 9
