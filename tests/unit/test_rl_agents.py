"""Unit tests for RL-specific training supervision agents."""
from __future__ import annotations

from typing import Any

import pytest

from wetrain import (
    EntropyCollapseAgent,
    Goal,
    Graph,
    GraphNode,
    KLDivergenceGuard,
    RewardCollapseRollbackAgent,
    TrainingState,
)
from wetrain.core.protocols import MutationProvider


class FakeMutations:
    """Minimal MutationProvider for testing agent apply methods."""

    def __init__(self, state: TrainingState, graph: Graph) -> None:
        self.state = state
        self.graph = graph
        self.learning_rates: list[float] = []
        self.checkpoint_restored: bool = False

    def set_learning_rate(self, value: float) -> None:
        self.learning_rates.append(value)
        self.state.learning_rate = value
        self.state.optimization["learning_rate"] = value

    def restore_latest_checkpoint(self) -> bool:
        self.checkpoint_restored = True
        return True

    def mark_recovered(self) -> None:
        self.state.status = "running"

    def set_diagnostic(self, name: str, value: Any) -> None:
        self.state.diagnostics[name] = value

    def set_entropy_coefficient(self, value: float) -> float:
        self.state.optimization["entropy_coefficient"] = value
        return value


def graph() -> Graph:
    return Graph().add_node(GraphNode(name="optimizer", kind="optimizer", config={"learning_rate": 0.001}))


def rl_state(**overrides: Any) -> TrainingState:
    defaults: dict[str, Any] = {
        "step": 5,
        "status": "running",
        "metrics": {"loss": 0.5, "reward": 1.0, "kl_divergence": 0.02, "entropy": 0.3},
        "optimization": {"learning_rate": 0.001},
        "learning_rate": 0.001,
    }
    defaults.update(overrides)
    return TrainingState(**defaults)


# ── KLDivergenceGuard ──────────────────────────────────────────────────


class TestKLDivergenceGuard:
    def test_no_action_when_kl_below_threshold(self) -> None:
        agent = KLDivergenceGuard(max_kl=0.1)
        s = rl_state(metrics={"loss": 0.5, "kl_divergence": 0.02, "entropy": 0.3, "reward": 1.0})
        agent.observe(s)
        assert agent.decide(graph(), s) is None

    def test_reduces_lr_when_kl_exceeds_threshold(self) -> None:
        agent = KLDivergenceGuard(max_kl=0.1, reduce_factor=0.5)
        s = rl_state(metrics={"loss": 0.5, "kl_divergence": 0.25, "entropy": 0.3, "reward": 1.0})
        agent.observe(s)
        decision = agent.decide(graph(), s)
        assert decision is not None
        assert decision.action == "adjust_learning_rate"
        assert decision.payload["learning_rate"] == pytest.approx(0.0005)
        assert decision.payload["kl_divergence"] == pytest.approx(0.25)

    def test_apply_sets_lr_and_diagnostics(self) -> None:
        agent = KLDivergenceGuard(max_kl=0.1, reduce_factor=0.5)
        s = rl_state(metrics={"loss": 0.5, "kl_divergence": 0.25, "entropy": 0.3, "reward": 1.0})
        g = graph()
        agent.observe(s)
        decision = agent.decide(g, s)
        assert decision is not None
        mutations = FakeMutations(s, g)
        agent.apply(g, mutations, decision)
        assert mutations.learning_rates == [pytest.approx(0.0005)]
        assert s.diagnostics["kl_divergence_guard_action"]["kl_divergence"] == pytest.approx(0.25)

    def test_respects_cooldown(self) -> None:
        agent = KLDivergenceGuard(max_kl=0.1, cooldown_steps=3)
        s1 = rl_state(step=5, metrics={"loss": 0.5, "kl_divergence": 0.25, "entropy": 0.3, "reward": 1.0})
        agent.observe(s1)
        d1 = agent.decide(graph(), s1)
        assert d1 is not None
        # Apply to mark action step
        g = graph()
        mutations = FakeMutations(s1, g)
        agent.apply(g, mutations, d1)
        # Step 6 is within cooldown
        s2 = rl_state(step=6, metrics={"loss": 0.5, "kl_divergence": 0.25, "entropy": 0.3, "reward": 1.0})
        agent.observe(s2)
        assert agent.decide(g, s2) is None
        # Step 9 is outside cooldown
        s3 = rl_state(step=9, metrics={"loss": 0.5, "kl_divergence": 0.25, "entropy": 0.3, "reward": 1.0})
        agent.observe(s3)
        assert agent.decide(g, s3) is not None

    def test_no_action_when_lr_already_at_min(self) -> None:
        agent = KLDivergenceGuard(max_kl=0.1, min_lr=0.001)
        s = rl_state(
            metrics={"loss": 0.5, "kl_divergence": 0.25, "entropy": 0.3, "reward": 1.0},
            learning_rate=0.001,
            optimization={"learning_rate": 0.001},
        )
        agent.observe(s)
        assert agent.decide(graph(), s) is None

    def test_custom_metric_name(self) -> None:
        agent = KLDivergenceGuard(max_kl=0.1, metric="kl")
        s = rl_state(metrics={"loss": 0.5, "kl": 0.25, "entropy": 0.3, "reward": 1.0})
        agent.observe(s)
        decision = agent.decide(graph(), s)
        assert decision is not None

    def test_plan_includes_strategy(self) -> None:
        agent = KLDivergenceGuard(max_kl=0.1)
        plan = agent.plan(Goal(primary_metric="loss", direction="min", target=0.0, max_steps=100))
        assert plan["strategy"] == "reduce learning rate when KL divergence exceeds threshold"
        assert plan["max_kl"] == 0.1

    def test_invalid_max_kl_raises(self) -> None:
        with pytest.raises(ValueError, match="max_kl"):
            KLDivergenceGuard(max_kl=0)

    def test_invalid_reduce_factor_raises(self) -> None:
        with pytest.raises(ValueError, match="reduce_factor"):
            KLDivergenceGuard(max_kl=0.1, reduce_factor=1.5)


# ── RewardCollapseRollbackAgent ─────────────────────────────────────────


class TestRewardCollapseRollbackAgent:
    def test_no_action_when_reward_stable(self) -> None:
        agent = RewardCollapseRollbackAgent(max_drop=0.5)
        s = rl_state(step=5, metrics={"loss": 0.5, "reward": 1.0, "kl_divergence": 0.02, "entropy": 0.3})
        s.record_history(5)
        # Need at least 2 history entries
        s.metrics["reward"] = 0.95
        s.record_history(6)
        s.step = 6
        assert agent.decide(graph(), s) is None

    def test_rollback_when_reward_collapses(self) -> None:
        agent = RewardCollapseRollbackAgent(max_drop=0.3, relative=False, cooldown_steps=0)
        s = TrainingState(
            step=5, status="running",
            metrics={"loss": 0.5, "reward": 1.0, "kl_divergence": 0.02, "entropy": 0.3},
            optimization={"learning_rate": 0.001},
            learning_rate=0.001,
        )
        s.diagnostics["can_recover"] = True
        s.record_history(4)  # step 4: reward=1.0
        s.metrics["reward"] = 0.3  # step 5: reward drops
        s.record_history(5)
        decision = agent.decide(graph(), s)
        assert decision is not None
        assert decision.action == "restore_checkpoint"
        assert decision.payload["drop"] == pytest.approx(0.7)

    def test_apply_restores_checkpoint(self) -> None:
        agent = RewardCollapseRollbackAgent(max_drop=0.3, relative=False, cooldown_steps=0)
        s = TrainingState(
            step=5, status="running",
            metrics={"loss": 0.5, "reward": 1.0, "kl_divergence": 0.02, "entropy": 0.3},
            optimization={"learning_rate": 0.001},
            learning_rate=0.001,
        )
        s.diagnostics["can_recover"] = True
        s.record_history(4)
        s.metrics["reward"] = 0.3
        s.record_history(5)
        g = graph()
        decision = agent.decide(g, s)
        assert decision is not None
        mutations = FakeMutations(s, g)
        agent.apply(g, mutations, decision)
        assert mutations.checkpoint_restored is True
        assert s.status == "running"
        assert "reward_collapse_rollback" in s.diagnostics

    def test_relative_threshold(self) -> None:
        agent = RewardCollapseRollbackAgent(max_drop=0.5, relative=True, cooldown_steps=0)
        s = TrainingState(
            step=5, status="running",
            metrics={"loss": 0.5, "reward": 2.0, "kl_divergence": 0.02, "entropy": 0.3},
            optimization={"learning_rate": 0.001},
            learning_rate=0.001,
        )
        s.diagnostics["can_recover"] = True
        s.record_history(4)
        # Drop of 1.2 > 0.5 * 2.0 = 1.0 → should trigger
        s.metrics["reward"] = 0.8
        s.record_history(5)
        decision = agent.decide(graph(), s)
        assert decision is not None

    def test_no_action_below_min_steps(self) -> None:
        agent = RewardCollapseRollbackAgent(max_drop=0.1, min_steps=10, cooldown_steps=0)
        s = rl_state(step=3, metrics={"loss": 0.5, "reward": 1.0, "kl_divergence": 0.02, "entropy": 0.3})
        s.diagnostics["can_recover"] = True
        s.record_history(2)
        s.metrics["reward"] = 0.1
        s.record_history(3)
        assert agent.decide(graph(), s) is None

    def test_no_action_without_recovery(self) -> None:
        agent = RewardCollapseRollbackAgent(max_drop=0.1, cooldown_steps=0)
        s = rl_state(step=5, metrics={"loss": 0.5, "reward": 1.0, "kl_divergence": 0.02, "entropy": 0.3})
        # can_recover is not set
        s.record_history(4)
        s.metrics["reward"] = 0.1
        s.record_history(5)
        assert agent.decide(graph(), s) is None

    def test_plan_includes_strategy(self) -> None:
        agent = RewardCollapseRollbackAgent(max_drop=0.5)
        plan = agent.plan(Goal(primary_metric="loss", direction="min", target=0.0, max_steps=100))
        assert plan["strategy"] == "rollback checkpoint when reward drops sharply"

    def test_invalid_max_drop_raises(self) -> None:
        with pytest.raises(ValueError, match="max_drop"):
            RewardCollapseRollbackAgent(max_drop=0)


# ── EntropyCollapseAgent ────────────────────────────────────────────────


class TestEntropyCollapseAgent:
    def test_no_action_when_entropy_healthy(self) -> None:
        agent = EntropyCollapseAgent(min_entropy=0.01)
        s = rl_state(metrics={"loss": 0.5, "reward": 1.0, "kl_divergence": 0.02, "entropy": 0.3})
        agent.observe(s)
        assert agent.decide(graph(), s) is None

    def test_reduces_lr_when_entropy_collapses(self) -> None:
        agent = EntropyCollapseAgent(min_entropy=0.1, lr_reduce_factor=0.5)
        s = rl_state(metrics={"loss": 0.5, "reward": 1.0, "kl_divergence": 0.02, "entropy": 0.005})
        agent.observe(s)
        decision = agent.decide(graph(), s)
        assert decision is not None
        assert decision.action == "adjust_learning_rate"
        assert decision.payload["learning_rate"] == pytest.approx(0.0005)

    def test_boosts_entropy_coefficient(self) -> None:
        agent = EntropyCollapseAgent(
            min_entropy=0.1,
            reduce_lr=False,
            boost_entropy_coeff=True,
            entropy_coeff_boost=0.02,
        )
        s = rl_state(
            metrics={"loss": 0.5, "reward": 1.0, "kl_divergence": 0.02, "entropy": 0.005},
            optimization={"learning_rate": 0.001, "entropy_coefficient": 0.01},
        )
        agent.observe(s)
        decision = agent.decide(graph(), s)
        assert decision is not None
        assert decision.action == "adjust_entropy_coefficient"
        assert decision.payload["entropy_coefficient"] == pytest.approx(0.03)

    def test_both_lr_and_entropy_coeff(self) -> None:
        agent = EntropyCollapseAgent(
            min_entropy=0.1,
            reduce_lr=True,
            boost_entropy_coeff=True,
            entropy_coeff_boost=0.02,
        )
        s = rl_state(
            metrics={"loss": 0.5, "reward": 1.0, "kl_divergence": 0.02, "entropy": 0.005},
            optimization={"learning_rate": 0.001, "entropy_coefficient": 0.01},
        )
        agent.observe(s)
        decision = agent.decide(graph(), s)
        assert decision is not None
        # LR adjustment takes priority as action name
        assert decision.action == "adjust_learning_rate"
        assert "learning_rate" in decision.payload
        assert "entropy_coefficient" in decision.payload

    def test_apply_sets_lr_and_entropy_coeff(self) -> None:
        agent = EntropyCollapseAgent(
            min_entropy=0.1,
            reduce_lr=True,
            boost_entropy_coeff=True,
            entropy_coeff_boost=0.02,
        )
        s = rl_state(
            metrics={"loss": 0.5, "reward": 1.0, "kl_divergence": 0.02, "entropy": 0.005},
            optimization={"learning_rate": 0.001, "entropy_coefficient": 0.01},
        )
        g = graph()
        agent.observe(s)
        decision = agent.decide(g, s)
        assert decision is not None
        mutations = FakeMutations(s, g)
        agent.apply(g, mutations, decision)
        assert mutations.learning_rates == [pytest.approx(0.0005)]
        assert s.optimization["entropy_coefficient"] == pytest.approx(0.03)
        assert "entropy_collapse_action" in s.diagnostics

    def test_warning_only_when_no_adjustments(self) -> None:
        agent = EntropyCollapseAgent(min_entropy=0.1, reduce_lr=False, boost_entropy_coeff=False)
        s = rl_state(
            metrics={"loss": 0.5, "reward": 1.0, "kl_divergence": 0.02, "entropy": 0.005},
            learning_rate=1e-8,  # below min_lr
        )
        agent.observe(s)
        decision = agent.decide(graph(), s)
        assert decision is not None
        assert decision.action == "entropy_warning"

    def test_respects_cooldown(self) -> None:
        agent = EntropyCollapseAgent(min_entropy=0.1, cooldown_steps=3)
        s1 = rl_state(step=5, metrics={"loss": 0.5, "reward": 1.0, "kl_divergence": 0.02, "entropy": 0.005})
        g = graph()
        agent.observe(s1)
        d1 = agent.decide(g, s1)
        assert d1 is not None
        mutations = FakeMutations(s1, g)
        agent.apply(g, mutations, d1)
        # Within cooldown
        s2 = rl_state(step=6, metrics={"loss": 0.5, "reward": 1.0, "kl_divergence": 0.02, "entropy": 0.005})
        agent.observe(s2)
        assert agent.decide(g, s2) is None
        # Outside cooldown
        s3 = rl_state(step=9, metrics={"loss": 0.5, "reward": 1.0, "kl_divergence": 0.02, "entropy": 0.005})
        agent.observe(s3)
        assert agent.decide(g, s3) is not None

    def test_custom_metric_name(self) -> None:
        agent = EntropyCollapseAgent(min_entropy=0.1, metric="policy_entropy")
        s = rl_state(metrics={"loss": 0.5, "reward": 1.0, "kl_divergence": 0.02, "policy_entropy": 0.005})
        agent.observe(s)
        decision = agent.decide(graph(), s)
        assert decision is not None

    def test_plan_includes_strategy(self) -> None:
        agent = EntropyCollapseAgent(min_entropy=0.1)
        plan = agent.plan(Goal(primary_metric="loss", direction="min", target=0.0, max_steps=100))
        assert plan["strategy"] == "adjust training when policy entropy collapses"
        assert "min_entropy" in plan

    def test_invalid_min_entropy_raises(self) -> None:
        with pytest.raises(ValueError, match="min_entropy"):
            EntropyCollapseAgent(min_entropy=-1)
