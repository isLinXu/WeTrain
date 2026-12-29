from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from wetrain.agents import AgentDecision, BaseAgent, StatefulAgent
from wetrain.core.goal import Goal
from wetrain.core.graph import Graph
from wetrain.core.protocols import MutationProvider
from wetrain.core.state import TrainingState
from wetrain.orchestration.agent_safety import EarlyStoppingAgent
from wetrain.orchestration.composite import ChainedAgent, CompositeAgent

# -- Helpers ------------------------------------------------------------------

def _make_state(**overrides) -> TrainingState:
    defaults = {"status": "running", "step": 1, "learning_rate": 0.01}
    defaults.update(overrides)
    state = TrainingState()
    for k, v in defaults.items():
        setattr(state, k, v)
    return state


class _AlwaysDecide(BaseAgent):
    name = "always-decide"

    def __init__(self, action: str = "adjust_learning_rate", payload: dict | None = None):
        self._action = action
        self._payload = payload or {}

    def decide(self, graph, state):
        return AgentDecision(action=self._action, reason="always", payload=dict(self._payload))

    def apply(self, graph, mutations, decision):
        pass


class _NeverDecide(BaseAgent):
    name = "never-decide"

    def decide(self, graph, state):
        return None

    def apply(self, graph, mutations, decision):
        pass


class _ObserveRecorder(BaseAgent):
    name = "observe-recorder"
    observed_count = 0

    def observe(self, state):
        self.observed_count += 1

    def decide(self, graph, state):
        return None

    def apply(self, graph, mutations, decision):
        pass


# -- CompositeAgent ------------------------------------------------------------


class TestCompositeAgent:
    def test_requires_at_least_one_child(self):
        with pytest.raises(ValueError, match="at least one"):
            CompositeAgent([])

    def test_first_child_wins(self):
        a1 = _AlwaysDecide(action="adjust_learning_rate", payload={"learning_rate": 0.001})
        a2 = _AlwaysDecide(action="freeze_modules", payload={"module_count": 1.0})
        comp = CompositeAgent([a1, a2])
        state = _make_state()
        graph = Graph()
        decision = comp.decide(graph, state)
        assert decision is not None
        assert decision.action == "adjust_learning_rate"
        assert "composite:always-decide" in decision.reason

    def test_second_child_wins_if_first_passes(self):
        a1 = _NeverDecide()
        a2 = _AlwaysDecide(action="freeze_modules")
        comp = CompositeAgent([a1, a2])
        state = _make_state()
        graph = Graph()
        decision = comp.decide(graph, state)
        assert decision is not None
        assert decision.action == "freeze_modules"

    def test_no_child_decides(self):
        comp = CompositeAgent([_NeverDecide(), _NeverDecide()])
        state = _make_state()
        graph = Graph()
        assert comp.decide(graph, state) is None

    def test_observe_delegates_to_all(self):
        o1 = _ObserveRecorder()
        o2 = _ObserveRecorder()
        comp = CompositeAgent([o1, o2])
        comp.observe(_make_state())
        assert o1.observed_count == 1
        assert o2.observed_count == 1

    def test_apply_delegates_to_winner(self):
        applied = []

        class ApplyTracker(BaseAgent):
            name = "tracker"
            def __init__(self, tag):
                self.tag = tag
            def decide(self, graph, state):
                return AgentDecision(action="adjust_learning_rate", reason="test", payload={"learning_rate": 0.001})
            def apply(self, graph, mutations, decision):
                applied.append(self.tag)

        comp = CompositeAgent([ApplyTracker("first"), ApplyTracker("second")])
        state = _make_state()
        graph = Graph()
        decision = comp.decide(graph, state)
        comp.apply(graph, MagicMock(), decision)
        assert applied == ["first"]

    def test_plan_aggregates_children(self):
        comp = CompositeAgent([_AlwaysDecide(), _NeverDecide()])
        plan = comp.plan(Goal(primary_metric="loss", direction="min", target=0.01, max_steps=10))
        assert plan["strategy"] == "composite first-decision-wins"
        assert len(plan["children"]) == 2

    def test_custom_name(self):
        comp = CompositeAgent([_AlwaysDecide()], name="my-comp")
        assert comp.name == "my-comp"

    def test_child_names(self):
        comp = CompositeAgent([_AlwaysDecide(), _NeverDecide()])
        assert comp.child_names == ["always-decide", "never-decide"]


# -- ChainedAgent --------------------------------------------------------------


class TestChainedAgent:
    def test_requires_at_least_one_child(self):
        with pytest.raises(ValueError, match="at least one"):
            ChainedAgent([])

    def test_collects_all_decisions(self):
        a1 = _AlwaysDecide(action="adjust_learning_rate", payload={"learning_rate": 0.001})
        a2 = _AlwaysDecide(action="freeze_modules", payload={"module_count": 1.0})
        chain = ChainedAgent([a1, a2])
        state = _make_state()
        graph = Graph()
        decision = chain.decide(graph, state)
        assert decision is not None
        assert decision.action == "chained"
        assert decision.payload["child_count"] == 2

    def test_apply_delegates_to_all(self, tmp_path):
        from wetrain import Experiment, InterventionPolicy
        applied = []

        class ApplyTracker(BaseAgent):
            name = "tracker"
            def __init__(self, tag):
                self.tag = tag
            def decide(self, graph, state):
                return AgentDecision(action="adjust_learning_rate", reason="test", payload={"learning_rate": 0.001})
            def apply(self, graph, mutations, decision):
                applied.append(self.tag)

        chain = ChainedAgent([ApplyTracker("a"), ApplyTracker("b")])
        bridge = (Experiment("chain").artifacts(tmp_path).agent(chain)
                  .interventions(InterventionPolicy.learning_rate(max_calls=2)).bridge())
        bridge.observe_step({"loss": 1.0}, step=1)
        bridge.finish(run_agents=False)
        assert applied == ["a", "b"]

    def test_no_child_decides(self):
        chain = ChainedAgent([_NeverDecide()])
        state = _make_state()
        graph = Graph()
        assert chain.decide(graph, state) is None

    def test_observe_delegates_to_all(self):
        o1 = _ObserveRecorder()
        o2 = _ObserveRecorder()
        chain = ChainedAgent([o1, o2])
        chain.observe(_make_state())
        assert o1.observed_count == 1
        assert o2.observed_count == 1

    def test_plan_aggregates_children(self):
        chain = ChainedAgent([_AlwaysDecide(), _NeverDecide()])
        plan = chain.plan(Goal(primary_metric="loss", direction="min", target=0.01, max_steps=10))
        assert plan["strategy"] == "chained all-decisions-applied"
        assert len(plan["children"]) == 2

    def test_custom_name(self):
        chain = ChainedAgent([_AlwaysDecide()], name="my-chain")
        assert chain.name == "my-chain"
