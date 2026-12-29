from __future__ import annotations

from collections import UserDict
from types import SimpleNamespace

import pytest

from wetrain import (
    AgentDecision,
    BaseAgent,
    HumanSupervisor,
    InterventionPolicy,
    InterventionTracker,
    RuntimeAgentCoordinator,
    TrainingState,
)
from wetrain.orchestration.composite import _expand_agent_decision


@pytest.mark.parametrize("action", ["", "   ", None, 3])
def test_agent_decision_requires_a_non_empty_action(action) -> None:
    with pytest.raises(ValueError, match="AgentDecision.action"):
        AgentDecision(action=action, reason="update learning rate")


@pytest.mark.parametrize("reason", ["", "   ", None, 3])
def test_agent_decision_requires_a_non_empty_reason(reason) -> None:
    with pytest.raises(ValueError, match="AgentDecision.reason"):
        AgentDecision(action="adjust_learning_rate", reason=reason)


@pytest.mark.parametrize("payload", [None, [], "learning_rate=0.01"])
def test_agent_decision_requires_mapping_payload(payload) -> None:
    with pytest.raises(TypeError, match="AgentDecision.payload"):
        AgentDecision(action="adjust_learning_rate", reason="update", payload=payload)


def test_agent_decision_normalizes_mapping_and_json_route() -> None:
    decision = AgentDecision(
        action="adjust_learning_rate",
        reason="update learning rate",
        payload=UserDict({"learning_rate": 0.01}),
        execution_path=[0, 2],
    )

    assert decision.payload == {"learning_rate": 0.01}
    assert type(decision.payload) is dict
    assert decision.execution_path == (0, 2)


@pytest.mark.parametrize("execution_path", [None, "0", 0])
def test_agent_decision_rejects_non_sequence_execution_path(execution_path) -> None:
    with pytest.raises(ValueError, match="execution_path must be a tuple or list"):
        AgentDecision("adjust_learning_rate", "update", execution_path=execution_path)


def test_runtime_coordinator_revalidates_mutated_decision() -> None:
    decision = AgentDecision("adjust_learning_rate", "update", {"learning_rate": 0.01})
    decision.action = []

    with pytest.raises(ValueError, match="AgentDecision.action"):
        RuntimeAgentCoordinator().intent_for(
            agent=SimpleNamespace(name="mutating-agent"),
            decision=decision,
            step=1,
        )


def test_mutated_payload_is_revalidated_at_review_and_execution_boundaries() -> None:
    decision = AgentDecision("adjust_learning_rate", "update", {"learning_rate": 0.01})
    decision.payload = []

    with pytest.raises(TypeError, match="AgentDecision.payload"):
        HumanSupervisor().review("agent", decision)
    with pytest.raises(TypeError, match="AgentDecision.payload"):
        InterventionPolicy().review(decision, TrainingState(), InterventionTracker())
    with pytest.raises(TypeError, match="AgentDecision.payload"):
        _expand_agent_decision(BaseAgent(), decision)
