from __future__ import annotations

from wetrain import AgentDecision, RuntimeAgentIntent, RuntimeBlackboard, RuntimeConflict


def intent(step: int, *, resource: str = "optimizer.learning_rate") -> RuntimeAgentIntent:
    decision = AgentDecision(
        action="adjust_learning_rate",
        reason=f"step {step}",
        payload={"learning_rate": 0.1 / max(step, 1)},
    )
    return RuntimeAgentIntent(
        agent=object(),
        agent_name=f"agent-{step}",
        action=decision.action,
        reason=decision.reason,
        payload=dict(decision.payload),
        step=step,
        decision=decision,
        priority=0.7,
        resource=resource,
    )


def test_blackboard_step_and_resource_indexes_track_eviction() -> None:
    blackboard = RuntimeBlackboard(max_intents=3, max_conflicts=2)
    first = intent(1)
    second = intent(2)
    third = intent(2, resource="model.parameters")
    fourth = intent(3)

    for item in (first, second, third, fourth):
        blackboard.publish(item)

    assert blackboard.intents == [second, third, fourth]
    assert blackboard.intents_for_step(1) == []
    assert blackboard.intents_for_step(2) == [second, third]
    assert blackboard.intents_for_resource("optimizer.learning_rate") == [second, fourth]
    assert blackboard.intents_for_resource("optimizer.learning_rate", step=2) == [second]
    assert blackboard.current_view(2)["resources"] == ["model.parameters", "optimizer.learning_rate"]


def test_blackboard_conflict_index_tracks_eviction() -> None:
    blackboard = RuntimeBlackboard(max_intents=3, max_conflicts=1)
    first = intent(1)
    second = intent(2)
    third = intent(3)

    blackboard.record_conflict(RuntimeConflict(step=1, resource=first.resource, selected=first, blocked=[]))
    blackboard.record_conflict(RuntimeConflict(step=2, resource=second.resource, selected=second, blocked=[first]))
    blackboard.record_conflict(RuntimeConflict(step=3, resource=third.resource, selected=third, blocked=[second]))

    assert [conflict.step for conflict in blackboard.conflicts] == [3]
    assert blackboard.current_view(1)["conflict_count"] == 0
    assert blackboard.current_view(3)["conflict_count"] == 1


def test_blackboard_zero_capacity_clears_indexes() -> None:
    blackboard = RuntimeBlackboard(max_intents=0, max_conflicts=0)
    first = intent(1)

    blackboard.publish(first)
    blackboard.record_conflict(RuntimeConflict(step=1, resource=first.resource, selected=first, blocked=[]))

    assert blackboard.intents == []
    assert blackboard.conflicts == []
    assert blackboard.intents_for_step(1) == []
    assert blackboard.intents_for_resource(first.resource) == []
    assert blackboard.current_view(1)["conflict_count"] == 0
