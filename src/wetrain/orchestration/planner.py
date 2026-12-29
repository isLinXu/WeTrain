from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from typing import Any

from ..agents import AgentDecision
from ..core.goal import Goal
from ..core.graph import Graph
from ..governance import canonical_action
from .coordination import (
    PRIORITY_BY_ACTION,
    RESOURCE_BY_ACTION,
    RuntimeAgentCoordinator,
    normalize_priority,
    overlapping_resource_scope,
)

_PROPOSAL_RISK_LEVELS = frozenset({"low", "medium", "high"})
_EXPLICIT_PROPOSAL_FIELDS = frozenset(
    {"action", "priority", "reason", "risk", "approval_required", "approved", "metadata"}
)
_CANONICAL_PRIORITIES = {
    canonical_action(action): priority for action, priority in PRIORITY_BY_ACTION.items()
}


@dataclass(slots=True)
class AgentPlan:
    agent: str
    goal_metric: str
    strategy: str
    actions: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class AgentProposal:
    agent: str
    action: str
    priority: float
    reason: str
    risk: str = "medium"
    approval_required: bool = False
    approved: bool | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    _owner_key: int | None = field(default=None, repr=False, compare=False)

    def to_dict(self) -> dict[str, Any]:
        return {key: value for key, value in asdict(self).items() if key != "_owner_key"}


def _proposal_owner_key(proposal: AgentProposal) -> tuple[str, int | str]:
    if proposal._owner_key is not None:
        return "instance", proposal._owner_key
    return "name", proposal.agent


def _validate_approval_state(proposal: AgentProposal) -> None:
    if type(proposal.approval_required) is not bool:
        raise ValueError("AgentProposal.approval_required must be a boolean")
    if proposal.approved is not None and type(proposal.approved) is not bool:
        raise ValueError("AgentProposal.approved must be a boolean or None")


def _validate_proposal(proposal: AgentProposal) -> float:
    if not isinstance(proposal.agent, str) or not proposal.agent.strip():
        raise ValueError("AgentProposal.agent must be a non-empty string")
    if not isinstance(proposal.action, str) or not proposal.action.strip():
        raise ValueError("AgentProposal.action must be a non-empty string")
    if not isinstance(proposal.reason, str) or not proposal.reason.strip():
        raise ValueError("AgentProposal.reason must be a non-empty string")
    if not isinstance(proposal.risk, str) or proposal.risk not in _PROPOSAL_RISK_LEVELS:
        raise ValueError("AgentProposal.risk must be one of: low, medium, high")
    if not isinstance(proposal.metadata, dict):
        raise ValueError("AgentProposal.metadata must be a mapping")
    _validate_approval_state(proposal)
    return normalize_priority(
        proposal.priority,
        error="AgentProposal.priority must be a finite non-negative number",
    )


@dataclass(slots=True)
class AgentPlanBundle:
    goal: dict[str, Any]
    plans: list[AgentPlan]
    proposals: list[AgentProposal] = field(default_factory=list)
    coordination: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "goal": dict(self.goal),
            "plans": [plan.to_dict() for plan in self.plans],
            "proposals": [proposal.to_dict() for proposal in self.proposals],
            "coordination": dict(self.coordination),
        }


class AgentCoordinator:
    """Detect lightweight conflicts among planned agent proposals."""

    def coordinate(self, proposals: list[AgentProposal]) -> dict[str, Any]:
        groups: dict[str, list[AgentProposal]] = {}
        priorities: dict[int, float] = {}
        selected_owners: dict[int, tuple[str, int | str]] = {}
        approval_blocked: list[dict[str, Any]] = []
        for proposal in proposals:
            priorities[id(proposal)] = _validate_proposal(proposal)
            action = canonical_action(proposal.action)
            resource = RESOURCE_BY_ACTION.get(action, action)
            if proposal.approved is False or (proposal.approval_required and proposal.approved is not True):
                approval_blocked.append(
                    {
                        "resource": resource,
                        "agent": proposal.agent,
                        "action": proposal.action,
                        "priority": priorities[id(proposal)],
                        "risk": proposal.risk,
                        "approval_required": proposal.approval_required,
                        "approved": proposal.approved,
                    }
                )
                continue
            groups.setdefault(resource, []).append(proposal)

        conflicts: list[dict[str, Any]] = []
        selected: list[dict[str, Any]] = []
        for resource, items in groups.items():
            if len(items) == 1:
                selected_item = {
                    "resource": resource,
                    "agent": items[0].agent,
                    "action": items[0].action,
                    "priority": priorities[id(items[0])],
                }
                selected.append(selected_item)
                selected_owners[id(selected_item)] = _proposal_owner_key(items[0])
                continue
            ranked = sorted(items, key=lambda item: priorities[id(item)], reverse=True)
            winner = ranked[0]
            conflicts.append(
                {
                    "resource": resource,
                    "selected": {
                        "agent": winner.agent,
                        "action": winner.action,
                        "priority": priorities[id(winner)],
                    },
                    "candidates": [
                        {
                            "agent": item.agent,
                            "action": item.action,
                            "priority": priorities[id(item)],
                            "risk": item.risk,
                        }
                        for item in ranked
                    ],
                }
            )
            selected_item = {
                "resource": resource,
                "agent": winner.agent,
                "action": winner.action,
                "priority": priorities[id(winner)],
            }
            selected.append(selected_item)
            selected_owners[id(selected_item)] = _proposal_owner_key(winner)

        ranked_selected = sorted(enumerate(selected), key=lambda pair: (-pair[1]["priority"], pair[0]))
        non_overlapping: list[dict[str, Any]] = []
        for _index, item in ranked_selected:
            blocker = next(
                (
                    candidate
                    for candidate in non_overlapping
                    if selected_owners[id(candidate)] != selected_owners[id(item)]
                    and overlapping_resource_scope(str(candidate["resource"]), str(item["resource"])) is not None
                ),
                None,
            )
            if blocker is None:
                non_overlapping.append(item)
                continue
            overlap_resource = overlapping_resource_scope(str(blocker["resource"]), str(item["resource"]))
            assert overlap_resource is not None
            conflicts.append(
                {
                    "resource": overlap_resource,
                    "selected": dict(blocker),
                    "candidates": [dict(blocker), dict(item)],
                }
            )

        return {
            "conflict_count": len(conflicts),
            "conflicts": conflicts,
            "selected": sorted(non_overlapping, key=lambda item: str(item["resource"])),
            "approval_blocked": approval_blocked,
        }


class AgentPlanner:
    """Build a lightweight run plan from the configured agents and goal."""

    def build(
        self,
        agents: list[Any],
        goal: Goal,
        graph: Graph,
        supervisor: Any | None = None,
        runtime_coordinator: RuntimeAgentCoordinator | None = None,
    ) -> AgentPlanBundle:
        if runtime_coordinator is not None and not isinstance(runtime_coordinator, RuntimeAgentCoordinator):
            raise TypeError("runtime_coordinator must be a RuntimeAgentCoordinator")
        plans: list[AgentPlan] = []
        proposals: list[AgentProposal] = []
        owners_by_key: dict[int, Any] = {}
        for agent in agents:
            owner_key = id(agent)
            owners_by_key[owner_key] = agent
            raw_plan = agent.plan(goal)
            if not isinstance(raw_plan, Mapping):
                raise ValueError("Agent.plan must return a mapping")
            agent_name = raw_plan.get("agent", getattr(agent, "name", "agent"))
            if not isinstance(agent_name, str) or not agent_name.strip():
                raise ValueError("Agent plan agent must be a non-empty string")
            strategy = raw_plan.get("strategy", "observe-and-act")
            if not isinstance(strategy, str) or not strategy.strip():
                raise ValueError(f"Agent plan strategy for {agent_name!r} must be a non-empty string")
            raw_actions = raw_plan.get("actions", [])
            if not isinstance(raw_actions, list):
                raise ValueError(f"Agent plan actions for {agent_name!r} must be a list")
            actions: list[str] = []
            for index, action in enumerate(raw_actions):
                if not isinstance(action, str) or not action.strip():
                    raise ValueError(
                        f"Agent plan action at index {index} for {agent_name!r} must be a non-empty string"
                    )
                actions.append(action)
            goal_metric = raw_plan.get("goal_metric", goal.primary_metric)
            if not isinstance(goal_metric, str) or not goal_metric.strip():
                raise ValueError(f"Agent plan goal_metric for {agent_name!r} must be a non-empty string")
            metadata = {
                key: value
                for key, value in raw_plan.items()
                if key not in {"agent", "goal_metric", "strategy", "actions", "proposals"}
            }
            plans.append(
                AgentPlan(
                    agent=agent_name,
                    goal_metric=goal_metric,
                    strategy=strategy,
                    actions=actions,
                    metadata=metadata,
                )
            )
            proposals.extend(self._proposals_for_plan(
                agent_name,
                strategy,
                actions,
                metadata,
                raw_plan,
                graph,
                owner_key=owner_key,
                action_priorities=(runtime_coordinator.action_priorities if runtime_coordinator is not None else None),
            ))
        for proposal in proposals:
            proposal.priority = _validate_proposal(proposal)
        proposals.sort(key=lambda proposal: proposal.priority, reverse=True)
        if supervisor is not None:
            proposals = [self._review_proposal(supervisor, proposal) for proposal in proposals]
        coordination = (
            self._coordinate_with_runtime(proposals, owners_by_key, runtime_coordinator)
            if runtime_coordinator is not None
            else AgentCoordinator().coordinate(proposals)
        )
        return AgentPlanBundle(
            goal={
                "primary_metric": goal.primary_metric,
                "direction": goal.direction,
                "target": goal.target,
                "max_steps": goal.max_steps,
            },
            plans=plans,
            proposals=proposals,
            coordination=coordination,
        )

    def _coordinate_with_runtime(
        self,
        proposals: list[AgentProposal],
        owners_by_key: dict[int, Any],
        coordinator: RuntimeAgentCoordinator,
    ) -> dict[str, Any]:
        """Preview using the same resource map and strategy as the runtime.

        Planning proposals do not necessarily know the dynamic action payload.
        Declared ``metadata.payload`` is forwarded; LR-only strategies receive
        a neutral finite LR when no planned LR value is available.
        """
        approval_blocked: list[dict[str, Any]] = []
        eligible: list[AgentProposal] = []
        for proposal in proposals:
            priority = _validate_proposal(proposal)
            action = canonical_action(proposal.action)
            resource = coordinator.resource_by_action.get(action, action)
            is_blocked = proposal.approved is False or (
                proposal.approval_required and proposal.approved is not True
            )
            if is_blocked:
                approval_blocked.append(
                    {
                        "resource": resource,
                        "agent": proposal.agent,
                        "action": proposal.action,
                        "priority": priority,
                        "risk": proposal.risk,
                        "approval_required": proposal.approval_required,
                        "approved": proposal.approved,
                    }
                )
            else:
                eligible.append(proposal)

        intents = []
        for proposal in eligible:
            owner_key = proposal._owner_key
            if owner_key is None or owner_key not in owners_by_key:
                raise ValueError("runtime coordination preview lost an Agent owner")
            owner = owners_by_key[owner_key]
            raw_payload = proposal.metadata.get("payload", {})
            if not isinstance(raw_payload, Mapping):
                raise ValueError("proposal metadata.payload must be a mapping for runtime coordination preview")
            payload = dict(raw_payload)
            if canonical_action(proposal.action) == "adjust_learning_rate":
                payload.setdefault("learning_rate", proposal.metadata.get("learning_rate", 0.0))
            decision = AgentDecision(proposal.action, proposal.reason, payload)
            intent = coordinator.intent_for(
                agent=owner,
                decision=decision,
                step=0,
                observed_step=0,
                timeline_id="plan-preview",
            )
            intent.agent_name = proposal.agent
            # Agent.plan() priorities describe this preview candidate; the
            # coordinator still supplies the matching runtime resources/strategy.
            intent.priority = proposal.priority
            intent.contributors = (proposal.agent,)
            intents.append(intent)

        result = coordinator.coordinate(intents)

        def summarize(intent: Any) -> dict[str, Any]:
            summary = {
                "resource": intent.resource,
                "agent": intent.agent_name,
                "action": intent.action,
                "priority": intent.priority,
            }
            if len(intent.contributors) > 1:
                summary["contributors"] = list(intent.contributors)
            return summary

        conflicts = [
            {
                "resource": conflict.resource,
                "selected": summarize(conflict.selected),
                "candidates": [summarize(conflict.selected), *(summarize(item) for item in conflict.blocked)],
            }
            for conflict in result.conflicts
        ]
        deferral_reasons = [
            {
                "resource": deferral.resource,
                "reason": deferral.reason,
                "minimum_priority": deferral.minimum_priority,
                "highest_priority": deferral.highest_priority,
                "deferred": [summarize(intent) for intent in deferral.deferred],
            }
            for deferral in result.deferrals
        ]
        declared_strategy_config = coordinator.strategy.checkpoint_config()
        strategy_config = declared_strategy_config if isinstance(declared_strategy_config, dict) else {}
        return {
            "conflict_count": len(conflicts),
            "conflicts": conflicts,
            "selected": sorted((summarize(intent) for intent in result.selected), key=lambda item: item["resource"]),
            "approval_blocked": approval_blocked,
            "deferred": [summarize(intent) for intent in result.deferred],
            "merged": [summarize(intent) for intent in result.merged],
            "strategy": type(coordinator.strategy).__name__,
            "strategy_config": strategy_config,
            "deferral_reasons": deferral_reasons,
            "preview_scope": "proposal-level; dynamic runtime payloads are not inferred",
        }

    def _proposals_for_plan(
        self,
        agent_name: str,
        strategy: str,
        actions: list[str],
        metadata: dict[str, Any],
        raw_plan: Mapping[str, Any],
        graph: Graph,
        *,
        owner_key: int,
        action_priorities: dict[str, float] | None,
    ) -> list[AgentProposal]:
        explicit = raw_plan.get("proposals")
        if explicit is not None:
            if not isinstance(explicit, list):
                raise ValueError("Agent plan 'proposals' must be a list or None")
            proposals: list[AgentProposal] = []
            for index, item in enumerate(explicit):
                if not isinstance(item, Mapping):
                    raise ValueError(f"Agent plan proposal at index {index} must be a mapping")
                unknown_fields = set(item) - _EXPLICIT_PROPOSAL_FIELDS
                if unknown_fields:
                    names = ", ".join(sorted(str(name) for name in unknown_fields))
                    raise ValueError(f"Agent plan proposal at index {index} has unsupported fields: {names}")
                action = item.get("action")
                if not isinstance(action, str) or not action.strip():
                    raise ValueError(f"Agent plan proposal at index {index} needs a non-empty string action")
                reason = item.get("reason", strategy)
                if not isinstance(reason, str) or not reason.strip():
                    raise ValueError(f"Agent plan proposal at index {index} needs a non-empty string reason")
                risk = item.get("risk", "medium")
                if not isinstance(risk, str) or risk not in _PROPOSAL_RISK_LEVELS:
                    raise ValueError(f"Agent plan proposal at index {index} risk must be one of: low, medium, high")
                metadata = item.get("metadata", {})
                if not isinstance(metadata, Mapping):
                    raise ValueError(f"Agent plan proposal at index {index} metadata must be a mapping")
                proposals.append(
                    AgentProposal(
                        agent=agent_name,
                        action=action,
                        priority=item.get("priority", 0.5),
                        reason=reason,
                        risk=risk,
                        approval_required=item.get("approval_required", False),
                        approved=item.get("approved"),
                        metadata=dict(metadata),
                        _owner_key=owner_key,
                    )
                )
            return proposals
        return [
            AgentProposal(
                agent=agent_name,
                action=action,
                priority=self._priority_for_action(action, graph, action_priorities=action_priorities),
                reason=strategy,
                risk=self._risk_for_action(action),
                metadata=dict(metadata),
                _owner_key=owner_key,
            )
            for action in actions
        ]

    def _priority_for_action(
        self,
        action: str,
        graph: Graph,
        *,
        action_priorities: dict[str, float] | None = None,
    ) -> float:
        action = canonical_action(action)
        if action_priorities is not None and action in action_priorities:
            return action_priorities[action]
        if action == "adjust_learning_rate":
            return 0.7 if "optimizer" in graph.nodes else 0.4
        return _CANONICAL_PRIORITIES.get(action, 0.5)

    def _risk_for_action(self, action: str) -> str:
        action = canonical_action(action)
        if action in {"persist_memory", "record_report"}:
            return "low"
        if action in {"restore_checkpoint", "adjust_learning_rate", "set_data_curriculum", "set_hard_sample_weight"}:
            return "medium"
        return "high"

    def _review_proposal(self, supervisor: Any, proposal: AgentProposal) -> AgentProposal:
        if hasattr(supervisor, "review_proposal"):
            approved, approval_required = supervisor.review_proposal(proposal)
            return AgentProposal(
                agent=proposal.agent,
                action=proposal.action,
                priority=proposal.priority,
                reason=proposal.reason,
                risk=proposal.risk,
                approval_required=approval_required,
                approved=approved,
                metadata=dict(proposal.metadata),
                _owner_key=proposal._owner_key,
            )
        return proposal
