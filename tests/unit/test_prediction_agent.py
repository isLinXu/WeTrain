"""Unit tests for statistical prediction agents."""

from __future__ import annotations

import pytest

from wetrain.agents.base import AgentDecision
from wetrain.agents.prediction import ExponentialSmoothingLRAgent
from wetrain.core.graph import Graph
from wetrain.core.state import TrainingState


class TestExponentialSmoothingLRAgent:
    def test_init_validates_alpha(self) -> None:
        with pytest.raises(ValueError, match="alpha"):
            ExponentialSmoothingLRAgent(alpha=0)
        with pytest.raises(ValueError, match="alpha"):
            ExponentialSmoothingLRAgent(alpha=1.0)

    def test_init_validates_beta(self) -> None:
        with pytest.raises(ValueError, match="beta"):
            ExponentialSmoothingLRAgent(beta=0)
        with pytest.raises(ValueError, match="beta"):
            ExponentialSmoothingLRAgent(beta=1.0)

    def test_init_validates_patience(self) -> None:
        with pytest.raises(ValueError, match="patience"):
            ExponentialSmoothingLRAgent(patience=0)

    def test_first_observe_sets_initial_level(self) -> None:
        agent = ExponentialSmoothingLRAgent(alpha=0.3, beta=0.1)
        state = TrainingState()
        state.metrics["loss"] = 1.0
        agent.observe(state)
        assert agent._level == 1.0
        assert agent._trend == 0.0

    def test_observe_updates_level_and_trend(self) -> None:
        agent = ExponentialSmoothingLRAgent(alpha=0.5, beta=0.5)
        state = TrainingState()
        state.metrics["loss"] = 10.0
        agent.observe(state)
        state.metrics["loss"] = 8.0
        agent.observe(state)
        # After two observations, level and trend should be updated
        assert agent._level is not None
        assert agent._trend is not None
        # Trend should be negative (decreasing loss)
        assert agent._trend < 0

    def test_degrade_metric_min_direction(self) -> None:
        agent = ExponentialSmoothingLRAgent(
            alpha=0.5, beta=0.5, patience=1, reduce_factor=0.5, min_lr=1e-6
        )
        state = TrainingState(learning_rate=0.1)
        graph = Graph()
        # Loss is decreasing (good) — no action
        for loss in [10.0, 9.0, 8.0]:
            state.metrics["loss"] = loss
            agent.observe(state)
        decision = agent.decide(graph, state)
        assert decision is None

        # Now loss starts increasing (bad) — predicted to degrade
        for loss in [8.0, 9.0, 10.0]:
            state.metrics["loss"] = loss
            agent.observe(state)
        decision = agent.decide(graph, state)
        assert decision is not None
        assert decision.action == "adjust_learning_rate"
        assert decision.payload["learning_rate"] == pytest.approx(0.05)

    def test_max_direction(self) -> None:
        agent = ExponentialSmoothingLRAgent(
            alpha=0.5, beta=0.5, patience=1, direction="max", metric="accuracy", reduce_factor=0.5, min_lr=1e-6
        )
        state = TrainingState(learning_rate=0.1)
        graph = Graph()
        # Accuracy decreasing (bad for max direction)
        for acc in [0.9, 0.8, 0.7]:
            state.metrics["accuracy"] = acc
            agent.observe(state)
        decision = agent.decide(graph, state)
        assert decision is not None
        assert decision.action == "adjust_learning_rate"

    def test_no_action_when_lr_at_min(self) -> None:
        agent = ExponentialSmoothingLRAgent(min_lr=1e-5, reduce_factor=0.5)
        state = TrainingState(learning_rate=1e-5)
        graph = Graph()
        state.metrics["loss"] = 10.0
        agent.observe(state)
        decision = agent.decide(graph, state)
        assert decision is None

    def test_patience_requires_consecutive_degradation(self) -> None:
        agent = ExponentialSmoothingLRAgent(
            alpha=0.5, beta=0.5, patience=3, reduce_factor=0.5
        )
        state = TrainingState(learning_rate=0.1)
        graph = Graph()
        # One degradation step — not enough
        for loss in [10.0, 11.0]:
            state.metrics["loss"] = loss
            agent.observe(state)
            decision = agent.decide(graph, state)
        assert decision is None
        assert agent._degradation_count == 1
        # Two more degradation steps — total 3, now enough
        for loss in [12.0, 13.0, 14.0]:
            state.metrics["loss"] = loss
            agent.observe(state)
            decision = agent.decide(graph, state)
        assert decision is not None
        assert agent._degradation_count >= 3

    def test_resets_degradation_count_on_improvement(self) -> None:
        agent = ExponentialSmoothingLRAgent(
            alpha=0.5, beta=0.5, patience=2, reduce_factor=0.5
        )
        state = TrainingState(learning_rate=0.1)
        graph = Graph()
        # Degradation
        for loss in [10.0, 11.0]:
            state.metrics["loss"] = loss
            agent.observe(state)
            agent.decide(graph, state)
        assert agent._degradation_count == 1
        # Improvement — count resets
        state.metrics["loss"] = 9.0
        agent.observe(state)
        agent.decide(graph, state)
        assert agent._degradation_count == 0

    def test_plan_returns_strategy(self) -> None:
        agent = ExponentialSmoothingLRAgent(
            alpha=0.3, beta=0.1, patience=2, reduce_factor=0.5
        )
        from wetrain.core.goal import Goal

        goal = Goal(primary_metric="loss", direction="min", target=0.0, max_steps=100)
        plan = agent.plan(goal)
        assert plan["agent"] == "exponential-smoothing-lr-agent"
        assert plan["strategy"] == "exponential smoothing trend prediction for proactive LR adjustment"
        assert plan["alpha"] == 0.3
        assert plan["beta"] == 0.1

    def test_apply_calls_set_learning_rate(self) -> None:
        agent = ExponentialSmoothingLRAgent()
        from unittest.mock import MagicMock

        mutations = MagicMock()
        decision = AgentDecision(
            action="adjust_learning_rate",
            reason="test",
            payload={"learning_rate": 0.05},
        )
        agent.apply(Graph(), mutations, decision)
        mutations.set_learning_rate.assert_called_once_with(0.05)


class TestExponentialSmoothingLRAgentConfidence:
    def test_init_validates_min_confidence(self) -> None:
        with pytest.raises(ValueError, match="min_confidence"):
            ExponentialSmoothingLRAgent(min_confidence=-0.1)
        with pytest.raises(ValueError, match="min_confidence"):
            ExponentialSmoothingLRAgent(min_confidence=1.5)

    def test_init_validates_confidence_window(self) -> None:
        with pytest.raises(ValueError, match="confidence_window"):
            ExponentialSmoothingLRAgent(confidence_window=1)

    def test_confidence_defaults_to_one_without_history(self) -> None:
        agent = ExponentialSmoothingLRAgent()
        assert agent.confidence() == 1.0

    def test_stable_trend_has_higher_confidence_than_volatile(self) -> None:
        stable = ExponentialSmoothingLRAgent(alpha=0.5, beta=0.5)
        volatile = ExponentialSmoothingLRAgent(alpha=0.5, beta=0.5)
        state = TrainingState()
        # Smoothly increasing loss → stable trend estimate.
        for loss in [10.0, 11.0, 12.0, 13.0, 14.0, 15.0]:
            state.metrics["loss"] = loss
            stable.observe(state)
        # Erratic loss → volatile trend estimate.
        for loss in [10.0, 20.0, 5.0, 25.0, 2.0, 30.0]:
            state.metrics["loss"] = loss
            volatile.observe(state)
        assert stable.confidence() > volatile.confidence()

    def test_decision_includes_confidence_payload(self) -> None:
        agent = ExponentialSmoothingLRAgent(
            alpha=0.5, beta=0.5, patience=1, reduce_factor=0.5, min_lr=1e-6
        )
        state = TrainingState(learning_rate=0.1)
        graph = Graph()
        for loss in [8.0, 9.0, 10.0]:
            state.metrics["loss"] = loss
            agent.observe(state)
        decision = agent.decide(graph, state)
        assert decision is not None
        assert "confidence" in decision.payload
        assert 0.0 <= decision.payload["confidence"] <= 1.0

    def test_high_min_confidence_defers_on_volatile_trend(self) -> None:
        agent = ExponentialSmoothingLRAgent(
            alpha=0.5,
            beta=0.5,
            patience=1,
            reduce_factor=0.5,
            min_lr=1e-6,
            min_confidence=0.99,
        )
        state = TrainingState(learning_rate=0.1)
        graph = Graph()
        # Erratic but overall-degrading loss → low confidence, action deferred.
        decision = None
        for loss in [10.0, 30.0, 12.0, 40.0, 15.0, 50.0]:
            state.metrics["loss"] = loss
            agent.observe(state)
            decision = agent.decide(graph, state)
        assert decision is None

    def test_plan_includes_confidence_fields(self) -> None:
        from wetrain.core.goal import Goal

        agent = ExponentialSmoothingLRAgent(min_confidence=0.3, confidence_window=7)
        goal = Goal(primary_metric="loss", direction="min", target=0.0, max_steps=100)
        plan = agent.plan(goal)
        assert plan["min_confidence"] == 0.3
        assert plan["confidence_window"] == 7
