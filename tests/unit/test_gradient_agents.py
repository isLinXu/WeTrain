"""Unit tests for gradient-signal-aware agents."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from wetrain.agents.base import AgentDecision
from wetrain.agents.gradient import GradientNoiseScaleAgent, MultivariateCovarianceAgent
from wetrain.core.goal import Goal
from wetrain.core.graph import Graph
from wetrain.core.state import TrainingState


class TestGradientNoiseScaleAgent:
    def test_init_validates_window(self) -> None:
        with pytest.raises(ValueError, match="window"):
            GradientNoiseScaleAgent(window=1)

    def test_init_validates_threshold(self) -> None:
        with pytest.raises(ValueError, match="threshold"):
            GradientNoiseScaleAgent(threshold=0)

    def test_init_validates_patience(self) -> None:
        with pytest.raises(ValueError, match="patience"):
            GradientNoiseScaleAgent(patience=0)

    def test_init_validates_reduce_factor(self) -> None:
        with pytest.raises(ValueError, match="reduce_factor"):
            GradientNoiseScaleAgent(reduce_factor=1.0)

    def test_noise_scale_none_before_two_samples(self) -> None:
        agent = GradientNoiseScaleAgent(window=4)
        state = TrainingState()
        state.metrics["gradient_norm"] = 1.0
        agent.observe(state)
        assert agent.noise_scale() is None

    def test_noise_scale_zero_for_constant_gradient(self) -> None:
        agent = GradientNoiseScaleAgent(window=4)
        state = TrainingState()
        for _ in range(4):
            state.metrics["gradient_norm"] = 2.0
            agent.observe(state)
        assert agent.noise_scale() == pytest.approx(0.0)

    def test_no_action_for_stable_gradients(self) -> None:
        agent = GradientNoiseScaleAgent(window=4, threshold=1.0, patience=1)
        state = TrainingState(learning_rate=0.1)
        graph = Graph()
        for _ in range(4):
            state.metrics["gradient_norm"] = 2.0
            agent.observe(state)
        assert agent.decide(graph, state) is None

    def test_reduces_lr_on_high_noise(self) -> None:
        agent = GradientNoiseScaleAgent(
            window=4, threshold=0.1, patience=1, reduce_factor=0.5, min_lr=1e-6
        )
        state = TrainingState(learning_rate=0.1)
        graph = Graph()
        # Highly volatile gradient norms → large coefficient of variation.
        for g in [0.1, 5.0, 0.1, 5.0]:
            state.metrics["gradient_norm"] = g
            agent.observe(state)
        decision = agent.decide(graph, state)
        assert decision is not None
        assert decision.action == "adjust_learning_rate"
        assert decision.payload["learning_rate"] == pytest.approx(0.05)
        assert decision.payload["noise_scale"] > 0.1
        assert decision.payload["recommended_batch_scale"] > 1.0

    def test_patience_requires_consecutive_high_noise(self) -> None:
        agent = GradientNoiseScaleAgent(
            window=4, threshold=0.1, patience=3, reduce_factor=0.5
        )
        state = TrainingState(learning_rate=0.1)
        graph = Graph()
        for g in [0.1, 5.0, 0.1, 5.0]:
            state.metrics["gradient_norm"] = g
            agent.observe(state)
        assert agent.decide(graph, state) is None
        assert agent._high_noise_count == 1

    def test_no_action_when_lr_at_min(self) -> None:
        agent = GradientNoiseScaleAgent(window=2, threshold=0.1, patience=1, min_lr=1e-5)
        state = TrainingState(learning_rate=1e-5)
        graph = Graph()
        for g in [0.1, 5.0]:
            state.metrics["gradient_norm"] = g
            agent.observe(state)
        assert agent.decide(graph, state) is None

    def test_apply_calls_set_learning_rate(self) -> None:
        agent = GradientNoiseScaleAgent()
        mutations = MagicMock()
        decision = AgentDecision(
            action="adjust_learning_rate", reason="t", payload={"learning_rate": 0.02}
        )
        agent.apply(Graph(), mutations, decision)
        mutations.set_learning_rate.assert_called_once_with(0.02)

    def test_plan_returns_strategy(self) -> None:
        agent = GradientNoiseScaleAgent(window=8, threshold=0.5)
        goal = Goal(primary_metric="loss", direction="min", target=0.0, max_steps=100)
        plan = agent.plan(goal)
        assert plan["agent"] == "gradient-noise-scale-agent"
        assert plan["window"] == 8
        assert plan["threshold"] == 0.5
        assert "adjust_learning_rate" in plan["actions"]


class TestMultivariateCovarianceAgent:
    def test_init_validates_window(self) -> None:
        with pytest.raises(ValueError, match="window"):
            MultivariateCovarianceAgent(window=1)

    def test_init_validates_direction(self) -> None:
        with pytest.raises(ValueError, match="direction"):
            MultivariateCovarianceAgent(direction="up")

    def test_init_validates_covariance_threshold(self) -> None:
        with pytest.raises(ValueError, match="covariance_threshold"):
            MultivariateCovarianceAgent(covariance_threshold=-1.0)

    def test_init_validates_reduce_factor(self) -> None:
        with pytest.raises(ValueError, match="reduce_factor"):
            MultivariateCovarianceAgent(reduce_factor=0.0)

    def test_reduces_lr_when_loss_and_grad_diverge(self) -> None:
        agent = MultivariateCovarianceAgent(window=4, reduce_factor=0.5, min_lr=1e-6)
        state = TrainingState(learning_rate=0.1)
        graph = Graph()
        # Loss rising together with gradient norm → positive covariance + degradation.
        for loss, grad in [(1.0, 1.0), (2.0, 2.0), (3.0, 3.0), (4.0, 4.0)]:
            state.metrics["loss"] = loss
            state.metrics["gradient_norm"] = grad
            agent.observe(state)
        decision = agent.decide(graph, state)
        assert decision is not None
        assert decision.action == "adjust_learning_rate"
        assert decision.payload["learning_rate"] == pytest.approx(0.05)
        assert decision.payload["covariance"] > 0

    def test_no_action_when_loss_improving(self) -> None:
        agent = MultivariateCovarianceAgent(window=4)
        state = TrainingState(learning_rate=0.1)
        graph = Graph()
        # Loss decreasing (improving) even if gradient norm decreasing too.
        for loss, grad in [(4.0, 4.0), (3.0, 3.0), (2.0, 2.0), (1.0, 1.0)]:
            state.metrics["loss"] = loss
            state.metrics["gradient_norm"] = grad
            agent.observe(state)
        assert agent.decide(graph, state) is None

    def test_no_action_when_covariance_negative(self) -> None:
        agent = MultivariateCovarianceAgent(window=4)
        state = TrainingState(learning_rate=0.1)
        graph = Graph()
        # Loss rising (degrading) but gradient norm falling → negative covariance.
        for loss, grad in [(1.0, 4.0), (2.0, 3.0), (3.0, 2.0), (4.0, 1.0)]:
            state.metrics["loss"] = loss
            state.metrics["gradient_norm"] = grad
            agent.observe(state)
        assert agent.decide(graph, state) is None

    def test_no_decision_before_window_full(self) -> None:
        agent = MultivariateCovarianceAgent(window=5)
        state = TrainingState(learning_rate=0.1)
        graph = Graph()
        for loss, grad in [(1.0, 1.0), (2.0, 2.0)]:
            state.metrics["loss"] = loss
            state.metrics["gradient_norm"] = grad
            agent.observe(state)
        assert agent.decide(graph, state) is None

    def test_ignores_steps_missing_a_signal(self) -> None:
        agent = MultivariateCovarianceAgent(window=3)
        state = TrainingState(learning_rate=0.1)
        # Only loss present, gradient_norm missing → observation skipped.
        state.metrics["loss"] = 1.0
        agent.observe(state)
        assert len(agent._primary) == 0

    def test_max_direction(self) -> None:
        agent = MultivariateCovarianceAgent(
            window=4, metric="accuracy", direction="max", reduce_factor=0.5, min_lr=1e-6
        )
        state = TrainingState(learning_rate=0.1)
        graph = Graph()
        # Accuracy falling (degrading for max) with gradient norm falling too
        # → positive covariance (both move down together).
        for acc, grad in [(0.9, 4.0), (0.8, 3.0), (0.7, 2.0), (0.6, 1.0)]:
            state.metrics["accuracy"] = acc
            state.metrics["gradient_norm"] = grad
            agent.observe(state)
        decision = agent.decide(graph, state)
        assert decision is not None
        assert decision.action == "adjust_learning_rate"

    def test_apply_calls_set_learning_rate(self) -> None:
        agent = MultivariateCovarianceAgent()
        mutations = MagicMock()
        decision = AgentDecision(
            action="adjust_learning_rate", reason="t", payload={"learning_rate": 0.03}
        )
        agent.apply(Graph(), mutations, decision)
        mutations.set_learning_rate.assert_called_once_with(0.03)

    def test_plan_returns_strategy(self) -> None:
        agent = MultivariateCovarianceAgent(window=6, secondary_metric="gradient_norm")
        goal = Goal(primary_metric="loss", direction="min", target=0.0, max_steps=100)
        plan = agent.plan(goal)
        assert plan["agent"] == "multivariate-covariance-agent"
        assert plan["secondary_metric"] == "gradient_norm"
        assert plan["window"] == 6
