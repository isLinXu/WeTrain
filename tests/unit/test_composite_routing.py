"""A reviewed command keeps its executor across later decisions and transports."""
from __future__ import annotations

import json
from dataclasses import asdict
from unittest.mock import MagicMock

import pytest

from wetrain import AgentDecision, BaseAgent, HumanSupervisor
from wetrain.core.graph import Graph
from wetrain.core.state import TrainingState
from wetrain.orchestration.composite import CompositeAgent
from wetrain.orchestration.coordination import MergeSameActionStrategy, RuntimeAgentCoordinator


class AtStep(BaseAgent):
    def __init__(self, step, name, action="adjust_learning_rate", value=0.05):
        self.step = step
        self.name = name
        self.action = action
        self.payload = {"learning_rate": value, "nested": {"original": True}}
        self.applied = []

    def decide(self, graph, state):
        if state.step == self.step:
            return AgentDecision(self.action, "original: reason", self.payload)
        return None

    def apply(self, graph, mutations, decision):
        self.applied.append(decision)


@pytest.mark.parametrize("later_step", [2, 3])
@pytest.mark.parametrize("nested", [False, True])
def test_delayed_decision_survives_new_winner_or_no_decision(later_step, nested):
    first, second = AtStep(1, "lr"), AtStep(2, "stop", "stop_training")
    comp = CompositeAgent([first, second])
    if nested:
        comp = CompositeAgent([AtStep(99, "idle"), comp])
    graph = Graph()
    old = comp.decide(graph, TrainingState(step=1))
    comp.decide(graph, TrainingState(step=later_step))
    # Exercise the serializable command, not an object-identity lookup cache.
    restored = AgentDecision(**json.loads(json.dumps(asdict(old))))
    comp.apply(graph, MagicMock(), restored)
    assert not second.applied
    assert len(first.applied) == 1
    assert first.applied[0].action == "adjust_learning_rate"
    assert first.applied[0].reason == "original: reason"
    assert first.applied[0].execution_path == ()


def test_pending_decisions_can_be_applied_in_reverse_order():
    children = [AtStep(1, "one"), AtStep(2, "two")]
    comp = CompositeAgent(children)
    decisions = [comp.decide(Graph(), TrainingState(step=step)) for step in (1, 2)]
    for decision in reversed(decisions):
        comp.apply(Graph(), MagicMock(), decision)
    assert [len(child.applied) for child in children] == [1, 1]


def test_review_snapshots_payload_and_route():
    child = AtStep(1, "one")
    comp = CompositeAgent([child])
    decision = comp.decide(Graph(), TrainingState(step=1))
    _, request = HumanSupervisor(auto_approve=set()).review(comp.name, decision)
    child.payload["nested"]["original"] = False
    assert decision.payload["nested"]["original"] is True
    decision.payload["nested"]["original"] = False
    decision.execution_path = (9,)
    assert request.payload["nested"]["original"] is True
    assert request.execution_path == (0,)


@pytest.mark.parametrize("path", [(), (9,), (0, 1)])
def test_missing_or_invalid_route_is_rejected_without_effect(path):
    child = AtStep(1, "one")
    comp = CompositeAgent([child])
    comp.decide(Graph(), TrainingState(step=1))
    with pytest.raises(ValueError):
        comp.apply(Graph(), MagicMock(), AgentDecision("adjust_learning_rate", "bad", execution_path=path))
    assert not child.applied


@pytest.mark.parametrize("path", [(-1,), (True,), ("0",)])
def test_decision_rejects_invalid_path_indices(path):
    with pytest.raises(ValueError, match="non-negative integer"):
        AgentDecision("adjust_learning_rate", "bad", execution_path=path)


def test_composite_topology_is_fixed_for_pending_commands():
    first = AtStep(1, "one")
    source = [first]
    comp = CompositeAgent(source)
    source.clear()
    assert comp.children == (first,)
    with pytest.raises(AttributeError):
        comp.children = ()


def test_merged_lr_preserves_selected_executor_path():
    first = AtStep(1, "one", value=0.02)
    comp = CompositeAgent([AtStep(99, "idle"), first])
    other = AtStep(1, "other", value=0.06)
    coordinator = RuntimeAgentCoordinator(strategy=MergeSameActionStrategy())
    intents = [coordinator.intent_for(agent=agent, decision=agent.decide(Graph(), TrainingState(step=1)), step=1)
               for agent in (comp, other)]
    selected = coordinator.coordinate(intents).selected[0]
    assert selected.decision.execution_path == (1,)
    selected.agent.apply(Graph(), MagicMock(), selected.decision)
    assert first.applied[0].payload["learning_rate"] == pytest.approx(0.04)
    assert not other.applied
