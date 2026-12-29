from __future__ import annotations

from types import SimpleNamespace

import pytest

from wetrain import (
    AgentCoordinator,
    AgentDecision,
    AgentPlanner,
    AgentProposal,
    CoordinationResolution,
    CoordinationStrategy,
    DeferLowPriorityStrategy,
    Goal,
    Graph,
    HumanSupervisor,
    MergeSameActionStrategy,
    RuntimeAgentCoordinator,
    RuntimeAgentIntent,
    RuntimeConflict,
    RuntimeDeferral,
    load_coordination_config,
)


def _intent(
    name: str,
    action: str,
    *,
    resource: str,
    priority: float,
    payload: dict[str, float] | None = None,
) -> RuntimeAgentIntent:
    decision = AgentDecision(action, f"{name} proposal", payload or {})
    return RuntimeAgentIntent(
        agent=SimpleNamespace(name=name),
        agent_name=name,
        action=action,
        reason=decision.reason,
        payload=dict(decision.payload),
        step=1,
        decision=decision,
        priority=priority,
        resource=resource,
    )


def test_merge_strategy_arbitrates_different_actions_on_one_resource() -> None:
    freeze = _intent("freeze-agent", "freeze_modules", resource="model.parameters", priority=0.6)
    unfreeze = _intent("unfreeze-agent", "unfreeze_modules", resource="model.parameters", priority=0.6)

    result = RuntimeAgentCoordinator(strategy=MergeSameActionStrategy()).coordinate([freeze, unfreeze])

    assert result.selected == [freeze]
    assert len(result.conflicts) == 1
    assert result.conflicts[0].selected is freeze
    assert result.conflicts[0].blocked == [unfreeze]


def test_action_aliases_share_canonical_resource_priority_and_merge() -> None:
    coordinator = RuntimeAgentCoordinator(strategy=MergeSameActionStrategy())
    canonical = coordinator.intent_for(
        agent=SimpleNamespace(name="canonical"),
        decision=AgentDecision("adjust_learning_rate", "canonical LR", {"learning_rate": 0.1}),
        step=1,
    )
    alias = coordinator.intent_for(
        agent=SimpleNamespace(name="alias"),
        decision=AgentDecision("set_learning_rate", "alias LR", {"learning_rate": 0.2}),
        step=1,
    )

    assert canonical.resource == alias.resource == "optimizer.learning_rate"
    assert canonical.priority == alias.priority
    result = coordinator.coordinate([canonical, alias])

    assert len(result.selected) == 1
    assert result.selected[0].action == "adjust_learning_rate"
    assert result.selected[0].payload["learning_rate"] == pytest.approx(0.15)


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"learning_rate": True},
        {"learning_rate": "0.01"},
        {"learning_rate": float("nan")},
        {"learning_rate": float("inf")},
        {"learning_rate": 10**500},
    ],
)
def test_lr_intents_require_explicit_finite_numeric_values(payload) -> None:
    coordinator = RuntimeAgentCoordinator(strategy=MergeSameActionStrategy())
    agent = SimpleNamespace(name="invalid-lr")

    with pytest.raises(ValueError, match="finite numeric learning_rate"):
        coordinator.intent_for(
            agent=agent,
            decision=AgentDecision("adjust_learning_rate", "invalid LR", payload),
            step=1,
        )


def test_coordinator_revalidates_mutated_lr_intents_before_arbitration() -> None:
    coordinator = RuntimeAgentCoordinator(strategy=MergeSameActionStrategy())
    intent = coordinator.intent_for(
        agent=SimpleNamespace(name="lr-agent"),
        decision=AgentDecision("adjust_learning_rate", "valid LR", {"learning_rate": 0.03}),
        step=1,
    )
    intent.payload["learning_rate"] = float("nan")

    with pytest.raises(ValueError, match="finite numeric learning_rate"):
        coordinator.coordinate([intent])


def test_resource_priority_arbitrates_after_compatible_actions_are_merged() -> None:
    lr_one = _intent(
        "lr-one", "adjust_learning_rate", resource="shared", priority=0.7,
        payload={"learning_rate": 0.1},
    )
    lr_two = _intent(
        "lr-two", "set_learning_rate", resource="shared", priority=0.7,
        payload={"learning_rate": 0.3},
    )
    freeze = _intent("freeze", "freeze_modules", resource="shared", priority=0.8)

    result = RuntimeAgentCoordinator(strategy=MergeSameActionStrategy()).coordinate([lr_one, lr_two, freeze])

    assert result.selected == [freeze]
    assert len(result.merged) == 1
    assert result.conflicts[-1].selected is freeze
    assert result.conflicts[-1].blocked == [lr_one, lr_two]


def test_defer_strategy_selects_one_highest_priority_owner_for_one_resource() -> None:
    intents = [
        _intent(
            f"agent-{index}",
            "adjust_learning_rate",
            resource="optimizer.learning_rate",
            priority=1.0 - index * 0.1,
            payload={"learning_rate": 0.1 / (index + 1)},
        )
        for index in range(4)
    ]

    result = RuntimeAgentCoordinator(strategy=DeferLowPriorityStrategy(min_priority=0.5)).coordinate(intents)

    assert result.selected == [intents[0]]
    assert {intent.agent_name for intent in result.deferred} == {
        "agent-1", "agent-2", "agent-3",
    }
    assert any(
        conflict.selected is intents[0]
        and {intent.agent_name for intent in conflict.blocked} == {"agent-1", "agent-2", "agent-3"}
        for conflict in result.conflicts
    )


@pytest.mark.parametrize(
    "min_priority",
    [True, False, "0.5", -0.01, float("nan"), float("inf"), 10**500],
)
def test_defer_strategy_rejects_invalid_priority_thresholds(min_priority) -> None:
    with pytest.raises(ValueError, match="min_priority must be a finite non-negative number"):
        DeferLowPriorityStrategy(min_priority=min_priority)


@pytest.mark.parametrize("min_priority", [0, 0.5, 1])
def test_defer_strategy_accepts_finite_priority_thresholds(min_priority) -> None:
    strategy = DeferLowPriorityStrategy(min_priority=min_priority)

    assert strategy.min_priority == float(min_priority)


def test_defer_strategy_withholds_all_intents_below_minimum_priority() -> None:
    intents = [
        _intent(
            "lr-one", "adjust_learning_rate", resource="optimizer.learning_rate", priority=0.7,
            payload={"learning_rate": 0.02},
        ),
        _intent(
            "lr-two", "adjust_learning_rate", resource="optimizer.learning_rate", priority=0.6,
            payload={"learning_rate": 0.03},
        ),
    ]

    result = RuntimeAgentCoordinator(
        strategy=DeferLowPriorityStrategy(min_priority=0.75)
    ).coordinate(intents)

    assert result.selected == []
    assert result.deferred == intents
    assert result.conflicts == []
    assert len(result.deferrals) == 1
    assert isinstance(result.deferrals[0], RuntimeDeferral)
    assert result.deferrals[0].reason == "priority_below_minimum"
    assert result.deferrals[0].minimum_priority == 0.75
    assert result.deferrals[0].highest_priority == 0.7
    assert result.to_dict()["deferrals"] == [result.deferrals[0].to_dict()]


def test_defer_strategy_threshold_applies_to_a_single_intent() -> None:
    intent = _intent(
        "low-priority", "adjust_learning_rate", resource="optimizer.learning_rate", priority=0.4,
        payload={"learning_rate": 0.02},
    )

    result = RuntimeAgentCoordinator(
        strategy=DeferLowPriorityStrategy(min_priority=0.5)
    ).coordinate([intent])

    assert result.selected == []
    assert result.deferred == [intent]
    assert result.deferrals[0].deferred == [intent]


def test_defer_strategy_rejects_legacy_ratio_argument() -> None:
    with pytest.raises(TypeError, match="defer_ratio"):
        DeferLowPriorityStrategy(defer_ratio=0.5)


@pytest.mark.parametrize(
    ("switch_priority", "lr_priority", "winner_action"),
    [
        (0.8, 0.7, "switch_optimizer"),
        (0.6, 0.7, "adjust_learning_rate"),
    ],
)
def test_parent_resource_conflicts_with_optimizer_controls(
    switch_priority: float,
    lr_priority: float,
    winner_action: str,
) -> None:
    coordinator = RuntimeAgentCoordinator(
        action_priorities={"switch_optimizer": switch_priority, "adjust_learning_rate": lr_priority}
    )
    switch_optimizer = coordinator.intent_for(
        agent=SimpleNamespace(name="switch-optimizer"),
        decision=AgentDecision("switch_optimizer", "replace the optimizer", {"name": "adam"}),
        step=1,
    )
    adjust_lr = coordinator.intent_for(
        agent=SimpleNamespace(name="lr-agent"),
        decision=AgentDecision("adjust_learning_rate", "change LR", {"learning_rate": 0.02}),
        step=1,
    )

    result = coordinator.coordinate([switch_optimizer, adjust_lr])

    assert [intent.action for intent in result.selected] == [winner_action]
    assert len(result.deferred) == 1
    assert len(result.conflicts) == 1
    assert result.conflicts[0].resource == "optimizer"


def test_sibling_optimizer_controls_can_be_selected_together() -> None:
    coordinator = RuntimeAgentCoordinator()
    adjust_lr = coordinator.intent_for(
        agent=SimpleNamespace(name="lr-agent"),
        decision=AgentDecision("adjust_learning_rate", "change LR", {"learning_rate": 0.02}),
        step=1,
    )
    adjust_scheduler = coordinator.intent_for(
        agent=SimpleNamespace(name="scheduler-agent"),
        decision=AgentDecision("set_scheduler_gamma", "change scheduler", {"gamma": 0.8}),
        step=1,
    )

    result = coordinator.coordinate([adjust_lr, adjust_scheduler])

    assert result.selected == [adjust_lr, adjust_scheduler]
    assert result.deferred == []
    assert result.conflicts == []


def test_plan_preview_uses_canonical_hierarchical_resource_conflicts() -> None:
    plan = AgentCoordinator().coordinate(
        [
            AgentProposal("lr-agent", "set_learning_rate", 0.7, "change LR"),
            AgentProposal("switch-agent", "switch_optimizer", 0.8, "replace optimizer"),
        ]
    )

    assert plan["conflict_count"] == 1
    assert plan["selected"] == [
        {"resource": "optimizer", "agent": "switch-agent", "action": "switch_optimizer", "priority": 0.8}
    ]
    assert plan["conflicts"][0]["resource"] == "optimizer"


def test_plan_preview_allows_sibling_optimizer_controls() -> None:
    plan = AgentCoordinator().coordinate(
        [
            AgentProposal("lr-agent", "set_learning_rate", 0.7, "change LR"),
            AgentProposal("scheduler-agent", "set_scheduler_gamma", 0.6, "change scheduler"),
        ]
    )

    assert plan["conflict_count"] == 0
    assert {item["resource"] for item in plan["selected"]} == {
        "optimizer.learning_rate", "optimizer.scheduler",
    }


def test_planner_uses_agent_instance_identity_for_hierarchical_conflicts() -> None:
    class ProposalAgent:
        name = "shared-agent-name"

        def __init__(self, proposals):
            self.proposals = proposals

        def plan(self, _goal):
            return {"agent": self.name, "proposals": self.proposals}

    switch = {"action": "switch_optimizer", "priority": 0.8}
    lr = {"action": "adjust_learning_rate", "priority": 0.7}
    planner = AgentPlanner()
    supervisor = HumanSupervisor(auto_approve={"switch_optimizer", "adjust_learning_rate"})

    separate_agents = planner.build(
        [ProposalAgent([switch]), ProposalAgent([lr])],
        Goal(),
        Graph(),
        supervisor=supervisor,
    )
    same_agent = planner.build([ProposalAgent([switch, lr])], Goal(), Graph(), supervisor=supervisor)

    assert [item["action"] for item in separate_agents.coordination["selected"]] == ["switch_optimizer"]
    assert separate_agents.coordination["conflict_count"] == 1
    assert {item["action"] for item in same_agent.coordination["selected"]} == {
        "switch_optimizer", "adjust_learning_rate",
    }
    assert same_agent.coordination["conflict_count"] == 0
    assert all("_owner_key" not in proposal.to_dict() for proposal in same_agent.proposals)


def test_planner_can_preview_with_the_configured_runtime_coordinator() -> None:
    class ActionPlanAgent:
        def __init__(self, name: str, action: str) -> None:
            self.name = name
            self.action = action

        def plan(self, _goal):
            return {"agent": self.name, "actions": [self.action]}

    runtime_coordinator = RuntimeAgentCoordinator(
        action_priorities={"switch_optimizer": 0.9, "adjust_learning_rate": 0.1},
    )
    plan = AgentPlanner().build(
        [
            ActionPlanAgent("switch-agent", "switch_optimizer"),
            ActionPlanAgent("lr-agent", "adjust_learning_rate"),
        ],
        Goal(),
        Graph(),
        runtime_coordinator=runtime_coordinator,
    )

    assert [item["action"] for item in plan.coordination["selected"]] == ["switch_optimizer"]
    assert plan.coordination["strategy"] == "PriorityWinsStrategy"
    assert plan.coordination["preview_scope"] == "proposal-level; dynamic runtime payloads are not inferred"


def test_runtime_preview_excludes_unapproved_proposals_before_arbitration() -> None:
    class ProposalAgent:
        def __init__(self, name: str, proposals: list[dict[str, object]]) -> None:
            self.name = name
            self.proposals = proposals

        def plan(self, _goal):
            return {"agent": self.name, "proposals": self.proposals}

    plan = AgentPlanner().build(
        [
            ProposalAgent(
                "pending-switch",
                [{"action": "switch_optimizer", "priority": 0.99, "approval_required": True}],
            ),
            ProposalAgent(
                "approved-lr",
                [{"action": "adjust_learning_rate", "priority": 0.7}],
            ),
        ],
        Goal(),
        Graph(),
        runtime_coordinator=RuntimeAgentCoordinator(),
    )

    assert [item["action"] for item in plan.coordination["selected"]] == ["adjust_learning_rate"]
    assert plan.coordination["conflict_count"] == 0
    assert plan.coordination["approval_blocked"] == [
        {
            "resource": "optimizer",
            "agent": "pending-switch",
            "action": "switch_optimizer",
            "priority": 0.99,
            "risk": "medium",
            "approval_required": True,
            "approved": None,
        }
    ]


def test_planner_preview_uses_runtime_merge_strategy_and_reports_merge() -> None:
    class LRPlanAgent:
        def __init__(self, name: str) -> None:
            self.name = name

        def plan(self, _goal):
            return {
                "agent": self.name,
                "proposals": [
                    {"action": "adjust_learning_rate", "priority": 0.7},
                ],
            }

    plan = AgentPlanner().build(
        [LRPlanAgent("first-lr"), LRPlanAgent("second-lr")],
        Goal(),
        Graph(),
        runtime_coordinator=RuntimeAgentCoordinator(strategy=MergeSameActionStrategy()),
    )

    assert plan.coordination["strategy"] == "MergeSameActionStrategy"
    assert len(plan.coordination["selected"]) == 1
    assert plan.coordination["selected"][0]["contributors"] == ["first-lr", "second-lr"]
    assert len(plan.coordination["merged"]) == 1


def test_planner_preview_records_priority_threshold_and_defer_reason() -> None:
    class LowPriorityPlanAgent:
        name = "low-priority-lr"

        def plan(self, _goal):
            return {
                "agent": self.name,
                "proposals": [{"action": "adjust_learning_rate", "priority": 0.4}],
            }

    plan = AgentPlanner().build(
        [LowPriorityPlanAgent()],
        Goal(),
        Graph(),
        runtime_coordinator=RuntimeAgentCoordinator(
            strategy=DeferLowPriorityStrategy(min_priority=0.5)
        ),
    )

    assert plan.coordination["strategy"] == "DeferLowPriorityStrategy"
    assert plan.coordination["strategy_config"] == {"min_priority": 0.5}
    assert plan.coordination["selected"] == []
    assert plan.coordination["deferred"] == [
        {
            "resource": "optimizer.learning_rate",
            "agent": "low-priority-lr",
            "action": "adjust_learning_rate",
            "priority": 0.4,
        }
    ]
    assert plan.coordination["deferral_reasons"] == [
        {
            "resource": "optimizer.learning_rate",
            "reason": "priority_below_minimum",
            "minimum_priority": 0.5,
            "highest_priority": 0.4,
            "deferred": plan.coordination["deferred"],
        }
    ]


def test_planner_preview_uses_custom_runtime_strategy() -> None:
    class LowestPriorityStrategy(CoordinationStrategy):
        def resolve(self, resource, intents):
            winner = min(intents, key=lambda intent: intent.priority)
            blocked = [intent for intent in intents if intent is not winner]
            conflicts = (
                [RuntimeConflict(step=winner.step, resource=resource, selected=winner, blocked=blocked)]
                if blocked
                else []
            )
            return CoordinationResolution(selected=[winner], conflicts=conflicts)

    class ProposalAgent:
        def __init__(self, name: str, action: str, priority: float) -> None:
            self.name = name
            self.action = action
            self.priority = priority

        def plan(self, _goal):
            return {
                "agent": self.name,
                "proposals": [{"action": self.action, "priority": self.priority}],
            }

    plan = AgentPlanner().build(
        [
            ProposalAgent("freeze-agent", "freeze_modules", 0.8),
            ProposalAgent("unfreeze-agent", "unfreeze_modules", 0.3),
        ],
        Goal(),
        Graph(),
        runtime_coordinator=RuntimeAgentCoordinator(strategy=LowestPriorityStrategy()),
    )

    assert plan.coordination["strategy"] == "LowestPriorityStrategy"
    assert [item["action"] for item in plan.coordination["selected"]] == ["unfreeze_modules"]
    assert plan.coordination["conflicts"][0]["candidates"][0]["action"] == "unfreeze_modules"


def test_custom_strategy_arbitrates_hierarchical_resource_conflicts() -> None:
    class LowestPriorityStrategy(CoordinationStrategy):
        def __init__(self) -> None:
            self.hierarchical_candidates: list[tuple[str, ...]] = []

        def resolve(self, resource, intents):
            if len(intents) > 1:
                self.hierarchical_candidates.append(tuple(intent.resource for intent in intents))
            winner = min(intents, key=lambda intent: intent.priority)
            blocked = [intent for intent in intents if intent is not winner]
            conflicts = (
                [RuntimeConflict(step=winner.step, resource=resource, selected=winner, blocked=blocked)]
                if blocked
                else []
            )
            return CoordinationResolution(selected=[winner], conflicts=conflicts)

    parent = _intent(
        "switch-agent", "switch_optimizer", resource="optimizer", priority=0.8,
    )
    child = _intent(
        "lr-agent", "adjust_learning_rate", resource="optimizer.learning_rate", priority=0.2,
        payload={"learning_rate": 0.02},
    )
    strategy = LowestPriorityStrategy()

    result = RuntimeAgentCoordinator(strategy=strategy).coordinate([parent, child])

    assert result.selected == [child]
    assert result.conflicts == [
        RuntimeConflict(step=1, resource="optimizer", selected=child, blocked=[parent])
    ]
    assert strategy.hierarchical_candidates == [("optimizer", "optimizer.learning_rate")]


def test_custom_strategy_keeps_sibling_resource_paths_independent() -> None:
    class SelectAllStrategy(CoordinationStrategy):
        def __init__(self) -> None:
            self.multi_candidate_calls = 0

        def resolve(self, resource, intents):
            if len(intents) > 1:
                self.multi_candidate_calls += 1
            return CoordinationResolution(selected=list(intents))

    learning_rate = _intent(
        "lr-agent", "adjust_learning_rate", resource="optimizer.learning_rate", priority=0.7,
        payload={"learning_rate": 0.02},
    )
    scheduler = _intent(
        "scheduler-agent", "set_scheduler_gamma", resource="optimizer.scheduler", priority=0.6,
        payload={"gamma": 0.8},
    )
    strategy = SelectAllStrategy()

    result = RuntimeAgentCoordinator(strategy=strategy).coordinate([learning_rate, scheduler])

    assert result.selected == [learning_rate, scheduler]
    assert result.conflicts == []
    assert strategy.multi_candidate_calls == 0


def test_custom_strategy_cannot_select_both_hierarchically_conflicting_paths() -> None:
    class SelectAllStrategy(CoordinationStrategy):
        def resolve(self, resource, intents):
            return CoordinationResolution(selected=list(intents))

    parent = _intent("switch-agent", "switch_optimizer", resource="optimizer", priority=0.8)
    child = _intent(
        "lr-agent", "adjust_learning_rate", resource="optimizer.learning_rate", priority=0.7,
        payload={"learning_rate": 0.02},
    )

    with pytest.raises(ValueError, match="at most one intent for overlapping resource paths"):
        RuntimeAgentCoordinator(strategy=SelectAllStrategy()).coordinate([parent, child])


def test_custom_strategy_cannot_duplicate_an_executable_intent() -> None:
    class DuplicateStrategy(CoordinationStrategy):
        def resolve(self, resource, intents):
            return CoordinationResolution(selected=[intents[0], intents[0]])

    intent = _intent(
        "lr-agent", "adjust_learning_rate", resource="optimizer.learning_rate", priority=0.7,
        payload={"learning_rate": 0.02},
    )

    with pytest.raises(ValueError, match="duplicate selected intent"):
        RuntimeAgentCoordinator(strategy=DuplicateStrategy()).coordinate([intent])


def test_custom_strategy_preserves_intents_without_agent_decision_objects() -> None:
    class PassthroughStrategy(CoordinationStrategy):
        def resolve(self, resource, intents):
            return CoordinationResolution(selected=list(intents))

    intent = RuntimeAgentIntent(
        agent=None,
        agent_name="legacy-agent",
        action="freeze_modules",
        reason="benchmark or external intent",
        payload={},
        step=1,
        decision=None,
        priority=0.7,
        resource="model.parameters",
    )

    result = RuntimeAgentCoordinator(strategy=PassthroughStrategy()).coordinate([intent])

    assert result.selected == [intent]
    assert result.selected[0] is intent


def test_custom_strategy_cannot_select_an_agent_outside_its_candidate_set() -> None:
    class ForeignOwnerStrategy(CoordinationStrategy):
        def resolve(self, resource, intents):
            foreign = _intent(
                "foreign-agent", "adjust_learning_rate", resource=resource, priority=0.9,
                payload={"learning_rate": 0.01},
            )
            return CoordinationResolution(selected=[foreign])

    candidate = _intent(
        "candidate-agent", "adjust_learning_rate", resource="optimizer.learning_rate", priority=0.7,
        payload={"learning_rate": 0.02},
    )

    with pytest.raises(ValueError, match="outside the candidate set"):
        RuntimeAgentCoordinator(strategy=ForeignOwnerStrategy()).coordinate([candidate])


def test_custom_strategy_must_account_for_every_input_intent() -> None:
    class SilentDropStrategy(CoordinationStrategy):
        def resolve(self, resource, intents):
            return CoordinationResolution(selected=[intents[0]])

    first = _intent(
        "first", "adjust_learning_rate", resource="optimizer.learning_rate", priority=0.8,
        payload={"learning_rate": 0.02},
    )
    second = _intent(
        "second", "adjust_learning_rate", resource="optimizer.learning_rate", priority=0.7,
        payload={"learning_rate": 0.01},
    )

    with pytest.raises(ValueError, match="omitted input intents"):
        RuntimeAgentCoordinator(strategy=SilentDropStrategy()).coordinate([first, second])


def test_custom_strategy_conflicts_must_match_executable_selection() -> None:
    class InconsistentConflictStrategy(CoordinationStrategy):
        def resolve(self, resource, intents):
            return CoordinationResolution(
                selected=list(intents),
                conflicts=[
                    RuntimeConflict(
                        step=intents[0].step,
                        resource=resource,
                        selected=intents[0],
                        blocked=[intents[1]],
                    )
                ],
            )

    first = _intent(
        "first", "adjust_learning_rate", resource="optimizer.learning_rate", priority=0.8,
        payload={"learning_rate": 0.02},
    )
    second = _intent(
        "second", "adjust_learning_rate", resource="optimizer.learning_rate", priority=0.7,
        payload={"learning_rate": 0.01},
    )

    with pytest.raises(ValueError, match="executable intent as conflict-blocked"):
        RuntimeAgentCoordinator(strategy=InconsistentConflictStrategy()).coordinate([first, second])


def test_custom_strategy_cannot_rewrite_submitted_intents() -> None:
    class MutatingStrategy(CoordinationStrategy):
        def resolve(self, _resource, intents):
            intent = intents[0]
            intent.action = "set_loss_temperature"
            intent.reason = "rewritten by strategy"
            intent.payload["config"]["scales"].append(2.0)
            return CoordinationResolution(selected=[intent])

    decision = AgentDecision(
        "set_loss_margin",
        "agent proposal",
        {"config": {"scales": [1.0]}},
    )
    intent = RuntimeAgentIntent(
        agent=SimpleNamespace(name="temperature-agent"),
        agent_name="temperature-agent",
        action=decision.action,
        reason=decision.reason,
        payload={"config": {"scales": [1.0]}},
        step=1,
        decision=decision,
        priority=0.7,
        resource="loss.config",
    )

    with pytest.raises(ValueError, match="must not mutate submitted intents"):
        RuntimeAgentCoordinator(strategy=MutatingStrategy()).coordinate([intent])

    assert intent.action == "set_loss_margin"
    assert intent.reason == "agent proposal"
    assert intent.decision.action == "set_loss_margin"
    assert intent.payload == {"config": {"scales": [1.0]}}
    assert intent.decision.payload == {"config": {"scales": [1.0]}}


def test_custom_strategy_keeps_source_intents_unchanged_when_resolution_raises() -> None:
    class MutateThenRaiseStrategy(CoordinationStrategy):
        def resolve(self, _resource, intents):
            intents[0].reason = "partially rewritten"
            raise RuntimeError("strategy failed")

    intent = _intent("agent", "freeze_modules", resource="model.parameters", priority=0.7)

    with pytest.raises(RuntimeError, match="strategy failed"):
        RuntimeAgentCoordinator(strategy=MutateThenRaiseStrategy()).coordinate([intent])

    assert intent.reason == "agent proposal"


def test_planner_preview_uses_runtime_resource_overrides() -> None:
    class ActionPlanAgent:
        def __init__(self, name: str, action: str) -> None:
            self.name = name
            self.action = action

        def plan(self, _goal):
            return {"agent": self.name, "actions": [self.action]}

    plan = AgentPlanner().build(
        [
            ActionPlanAgent("freeze-agent", "freeze_modules"),
            ActionPlanAgent("lr-agent", "adjust_learning_rate"),
        ],
        Goal(),
        Graph(),
        runtime_coordinator=RuntimeAgentCoordinator(
            action_priorities={"freeze_modules": 0.8, "adjust_learning_rate": 0.7},
            resource_by_action={"freeze_modules": "optimizer"},
        ),
    )

    assert [item["action"] for item in plan.coordination["selected"]] == ["freeze_modules"]
    assert plan.coordination["conflict_count"] == 1
    assert plan.coordination["conflicts"][0]["resource"] == "optimizer"


@pytest.mark.parametrize("priority", [-1.0, float("nan"), float("inf"), True, None, "0.7", 10**500])
def test_plan_preview_rejects_invalid_proposal_priorities(priority) -> None:
    proposal = AgentProposal("agent", "adjust_learning_rate", 0.7, "test")
    proposal.priority = priority

    with pytest.raises(ValueError, match="finite non-negative"):
        AgentCoordinator().coordinate([proposal])


def test_planner_does_not_coerce_boolean_priority_into_valid_number() -> None:
    class InvalidPriorityAgent:
        name = "invalid-priority-agent"

        def plan(self, goal):
            return {
                "agent": self.name,
                "proposals": [
                    {"action": "adjust_learning_rate", "priority": True},
                ],
            }

    with pytest.raises(ValueError, match="finite non-negative"):
        AgentPlanner().build([InvalidPriorityAgent()], Goal(), Graph())


def test_unapproved_high_priority_proposal_cannot_block_approved_control() -> None:
    class ProposalAgent:
        def __init__(self, name: str, action: str, priority: float, risk: str) -> None:
            self.name = name
            self.action = action
            self.priority = priority
            self.risk = risk

        def plan(self, _goal):
            return {
                "agent": self.name,
                "proposals": [
                    {
                        "action": self.action,
                        "priority": self.priority,
                        "risk": self.risk,
                    }
                ],
            }

    plan = AgentPlanner().build(
        [
            ProposalAgent("switch-agent", "switch_optimizer", 0.8, "high"),
            ProposalAgent("lr-agent", "adjust_learning_rate", 0.7, "medium"),
        ],
        Goal(),
        Graph(),
        supervisor=HumanSupervisor(),
    )

    assert [item["action"] for item in plan.coordination["selected"]] == ["adjust_learning_rate"]
    assert plan.coordination["conflict_count"] == 0
    assert plan.coordination["approval_blocked"] == [
        {
            "resource": "optimizer",
            "agent": "switch-agent",
            "action": "switch_optimizer",
            "priority": 0.8,
            "risk": "high",
            "approval_required": True,
            "approved": False,
        }
    ]


def test_plan_preview_rejects_coerced_approval_flags() -> None:
    proposal = AgentProposal("agent", "adjust_learning_rate", 0.7, "test")
    proposal.approval_required = "false"

    with pytest.raises(ValueError, match="approval_required must be a boolean"):
        AgentCoordinator().coordinate([proposal])


def test_plan_preview_keeps_auto_approved_action_alias_eligible() -> None:
    class LegacyLRAgent:
        name = "legacy-lr-agent"

        def plan(self, _goal):
            return {
                "agent": self.name,
                "proposals": [
                    {
                        "action": "set_learning_rate",
                        "priority": 0.7,
                        "risk": "medium",
                    }
                ],
            }

    plan = AgentPlanner().build([LegacyLRAgent()], Goal(), Graph(), supervisor=HumanSupervisor())

    assert plan.proposals[0].approved is True
    assert plan.proposals[0].approval_required is False
    assert plan.coordination["selected"][0]["action"] == "set_learning_rate"
    assert plan.coordination["approval_blocked"] == []


@pytest.mark.parametrize(
    ("proposals", "message"),
    [
        ([{}], "non-empty string action"),
        ([42], "must be a mapping"),
        ([{"action": "adjust_learning_rate", "risk": "hgh"}], "risk must be one of"),
        ([{"action": "adjust_learning_rate", "metadata": []}], "metadata must be a mapping"),
        ([{"action": "adjust_learning_rate", "unexpected": True}], "unsupported fields"),
        ({"action": "adjust_learning_rate"}, "proposals.*must be a list"),
    ],
)
def test_planner_rejects_malformed_explicit_proposals(proposals, message: str) -> None:
    class MalformedProposalAgent:
        name = "malformed-proposal-agent"

        def plan(self, _goal):
            return {"agent": self.name, "proposals": proposals}

    with pytest.raises(ValueError, match=message):
        AgentPlanner().build(
            [MalformedProposalAgent()], Goal(), Graph(), supervisor=HumanSupervisor()
        )


@pytest.mark.parametrize(
    ("raw_plan", "message"),
    [
        (None, "Agent.plan must return a mapping"),
        ([], "Agent.plan must return a mapping"),
        ({"agent": 7}, "Agent plan agent must be a non-empty string"),
        ({"strategy": " "}, "strategy .* must be a non-empty string"),
        ({"actions": "adjust_learning_rate"}, "actions .* must be a list"),
        ({"actions": [True]}, "action at index 0 .* must be a non-empty string"),
        ({"goal_metric": None}, "goal_metric .* must be a non-empty string"),
    ],
)
def test_planner_validates_agent_plan_shape(raw_plan, message: str) -> None:
    class InvalidPlanAgent:
        name = "invalid-plan-agent"

        def plan(self, _goal):
            return raw_plan

    with pytest.raises(ValueError, match=message):
        AgentPlanner().build([InvalidPlanAgent()], Goal(), Graph())


def test_legacy_action_alias_has_same_plan_priority_and_risk() -> None:
    class PlanAgent:
        def __init__(self, action: str) -> None:
            self.name = action
            self.action = action

        def plan(self, _goal):
            return {"agent": self.name, "actions": [self.action]}

    planner = AgentPlanner()
    legacy = planner.build([PlanAgent("set_learning_rate")], Goal(), Graph(), HumanSupervisor())
    canonical = planner.build([PlanAgent("adjust_learning_rate")], Goal(), Graph(), HumanSupervisor())

    assert (legacy.proposals[0].priority, legacy.proposals[0].risk) == (
        canonical.proposals[0].priority,
        canonical.proposals[0].risk,
    )
    assert legacy.proposals[0].approved is True
    assert legacy.coordination["selected"][0]["action"] == "set_learning_rate"


@pytest.mark.parametrize(("agent", "action"), [("", "adjust_learning_rate"), ("agent", " ")])
def test_plan_preview_requires_agent_and_action_names(agent: str, action: str) -> None:
    proposal = AgentProposal(agent, action, 0.5, "test")

    with pytest.raises(ValueError, match="non-empty string"):
        AgentCoordinator().coordinate([proposal])


@pytest.mark.parametrize(
    ("action", "payload"),
    [
        ("adjust_max_grad_norm", {"max_grad_norm": 1.0}),
        ("adjust_kl_coefficient", {"kl_coefficient": 0.1}),
        ("adjust_entropy_coefficient", {"entropy_coefficient": 0.01}),
        ("adjust_scheduler_gamma", {"gamma": 0.9}),
    ],
)
def test_optimizer_replacement_conflicts_with_each_optimizer_child_control(action, payload) -> None:
    coordinator = RuntimeAgentCoordinator(action_priorities={"switch_optimizer": 0.8})
    switch_optimizer = coordinator.intent_for(
        agent=SimpleNamespace(name="switch-agent"),
        decision=AgentDecision("switch_optimizer", "replace optimizer", {"name": "adam"}),
        step=1,
    )
    child_control = coordinator.intent_for(
        agent=SimpleNamespace(name="child-agent"),
        decision=AgentDecision(action, "update optimizer control", payload),
        step=1,
    )

    result = coordinator.coordinate([child_control, switch_optimizer])

    assert result.selected == [switch_optimizer]
    assert result.deferred == [child_control]
    assert result.conflicts[0].resource == "optimizer"


@pytest.mark.parametrize(
    "strategy",
    [MergeSameActionStrategy(), DeferLowPriorityStrategy(min_priority=0.5)],
)
def test_winning_composed_agent_keeps_its_ordered_resource_command_bundle(strategy) -> None:
    chain_agent = SimpleNamespace(name="chain-agent")
    first = _intent(
        "chain-agent", "adjust_learning_rate", resource="shared", priority=0.7,
        payload={"learning_rate": 0.05},
    )
    second = _intent("chain-agent", "freeze_modules", resource="shared", priority=0.6)
    first.agent = chain_agent
    second.agent = chain_agent
    competitor = _intent("competitor", "freeze_modules", resource="shared", priority=0.6)

    result = RuntimeAgentCoordinator(strategy=strategy).coordinate([first, second, competitor])

    assert result.selected == [first, second]
    assert result.conflicts[0].selected is first
    assert result.conflicts[0].blocked == [competitor]


@pytest.mark.parametrize(
    ("priorities", "expected"),
    [
        ([0.0, 0.0], 0.15),
        ([1e308, 1e308], 0.15),
    ],
)
def test_lr_merge_handles_zero_and_large_priorities(priorities: list[float], expected: float) -> None:
    intents = [
        _intent(
            f"agent-{index}", "adjust_learning_rate", resource="optimizer.learning_rate",
            priority=priority, payload={"learning_rate": lr},
        )
        for index, (priority, lr) in enumerate(zip(priorities, [0.1, 0.2], strict=True))
    ]

    result = RuntimeAgentCoordinator(strategy=MergeSameActionStrategy()).coordinate(intents)

    assert result.selected[0].payload["learning_rate"] == pytest.approx(expected)
    if priorities[0] > 0:
        assert result.selected[0].priority == priorities[0]


@pytest.mark.parametrize("priority", [-1.0, float("nan"), float("inf"), True, 10**500])
def test_invalid_intent_priorities_are_rejected(priority: float) -> None:
    intent = _intent(
        "invalid", "adjust_learning_rate", resource="optimizer.learning_rate", priority=priority
    )

    with pytest.raises(ValueError, match="finite non-negative"):
        RuntimeAgentCoordinator().coordinate([intent])


@pytest.mark.parametrize("priority", [-1.0, float("nan"), float("inf"), True, 10**500])
def test_invalid_configured_action_priorities_are_rejected(priority: float) -> None:
    with pytest.raises(ValueError, match="finite non-negative"):
        RuntimeAgentCoordinator(action_priorities={"adjust_learning_rate": priority})


@pytest.mark.parametrize("resource", ["", "   ", None])
def test_invalid_configured_resources_are_rejected(resource: str | None) -> None:
    with pytest.raises(ValueError, match="non-empty string"):
        RuntimeAgentCoordinator(resource_by_action={"adjust_learning_rate": resource})  # type: ignore[dict-item]


def test_conflicting_alias_configuration_is_rejected() -> None:
    with pytest.raises(ValueError, match="conflicting coordination entries"):
        RuntimeAgentCoordinator(
            action_priorities={"adjust_learning_rate": 0.7, "set_learning_rate": 0.8}
        )


def test_coordination_config_alias_override_replaces_default_canonical_entry() -> None:
    resources, priorities = load_coordination_config(
        {
            "resource_by_action": {"set_learning_rate": "optimizer.custom_lr"},
            "priority_by_action": {"set_learning_rate": 0.8},
        }
    )
    coordinator = RuntimeAgentCoordinator(resource_by_action=resources, action_priorities=priorities)
    intent = coordinator.intent_for(
        agent=SimpleNamespace(name="legacy-agent"),
        decision=AgentDecision("set_learning_rate", "legacy alias", {"learning_rate": 0.04}),
        step=1,
    )

    assert resources["adjust_learning_rate"] == "optimizer.custom_lr"
    assert priorities["adjust_learning_rate"] == 0.8
    assert intent.resource == "optimizer.custom_lr"
    assert intent.priority == 0.8
