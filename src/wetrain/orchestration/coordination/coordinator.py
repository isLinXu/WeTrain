"""RuntimeBlackboard and RuntimeAgentCoordinator."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from math import isfinite
from typing import Any

from ...agents import AgentDecision
from ...governance.policy import canonical_action
from .resolution import (
    _enforce_hierarchical_resource_exclusivity,
    _enforce_single_owner_per_resource,
    _preserve_agent_command_order,
    _propagate_owner_provenance,
    _resolve_strategy,
    _validate_strategy_resolution,
)
from .strategies import (
    _BUILTIN_COORDINATION_STRATEGIES,
    CoordinationStrategy,
    DeferLowPriorityStrategy,
    MergeSameActionStrategy,
    PriorityWinsStrategy,
)
from .types import (
    PRIORITY_BY_ACTION,
    RESOURCE_BY_ACTION,
    CoordinationResolution,
    RuntimeAgentIntent,
    RuntimeConflict,
    RuntimeCoordinationResult,
    RuntimeDeferral,
    _canonical_json,
    _canonicalize_action_map,
    _normalize_json_mapping,
    _normalize_learning_rate,
    _qualified_type_name,
    normalize_priority,
)


@dataclass
class RuntimeBlackboard:
    max_intents: int = 1000
    max_conflicts: int = 500
    _intents: deque[RuntimeAgentIntent] = field(default_factory=deque)
    _conflicts: deque[RuntimeConflict] = field(default_factory=deque)
    _intents_by_step: dict[int, deque[RuntimeAgentIntent]] = field(default_factory=dict, repr=False)
    _intents_by_resource: dict[str, deque[RuntimeAgentIntent]] = field(default_factory=dict, repr=False)
    _intents_by_step_resource: dict[tuple[int, str], deque[RuntimeAgentIntent]] = field(default_factory=dict, repr=False)
    _conflicts_by_step: dict[int, deque[RuntimeConflict]] = field(default_factory=dict, repr=False)

    @property
    def intents(self) -> list[RuntimeAgentIntent]:
        return list(self._intents)

    @property
    def conflicts(self) -> list[RuntimeConflict]:
        return list(self._conflicts)

    def publish(self, intent: RuntimeAgentIntent) -> None:
        self._intents.append(intent)
        self._intents_by_step.setdefault(intent.step, deque()).append(intent)
        self._intents_by_resource.setdefault(intent.resource, deque()).append(intent)
        self._intents_by_step_resource.setdefault((intent.step, intent.resource), deque()).append(intent)
        self._trim_intents()

    def record_conflict(self, conflict: RuntimeConflict) -> None:
        self._conflicts.append(conflict)
        self._conflicts_by_step.setdefault(conflict.step, deque()).append(conflict)
        self._trim_conflicts()

    def intents_for_step(self, step: int) -> list[RuntimeAgentIntent]:
        return list(self._intents_by_step.get(step, ()))

    def intents_for_resource(self, resource: str, *, step: int | None = None) -> list[RuntimeAgentIntent]:
        if step is not None:
            return list(self._intents_by_step_resource.get((step, resource), ()))
        return list(self._intents_by_resource.get(resource, ()))

    def has_intent(self, resource: str, *, step: int | None = None) -> bool:
        return bool(self.intents_for_resource(resource, step=step))

    def current_view(self, step: int) -> dict[str, Any]:
        step_intents = self.intents_for_step(step)
        return {
            "step": step,
            "intents": [intent.to_dict() for intent in step_intents],
            "resources": sorted({intent.resource for intent in step_intents}),
            "conflict_count": len(self._conflicts_by_step.get(step, ())),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "intents": [intent.to_dict() for intent in self._intents],
            "conflicts": [conflict.to_dict() for conflict in self._conflicts],
            "max_intents": self.max_intents,
            "max_conflicts": self.max_conflicts,
        }

    def _trim_intents(self) -> None:
        max_intents = max(0, self.max_intents)
        while len(self._intents) > max_intents:
            evicted = self._intents.popleft()
            self._remove_indexed_item(self._intents_by_step, evicted.step, evicted)
            self._remove_indexed_item(self._intents_by_resource, evicted.resource, evicted)
            self._remove_indexed_item(self._intents_by_step_resource, (evicted.step, evicted.resource), evicted)

    def _trim_conflicts(self) -> None:
        max_conflicts = max(0, self.max_conflicts)
        while len(self._conflicts) > max_conflicts:
            evicted = self._conflicts.popleft()
            self._remove_indexed_item(self._conflicts_by_step, evicted.step, evicted)

    def _remove_indexed_item(self, index: dict[Any, deque[Any]], key: Any, item: Any) -> None:
        bucket = index.get(key)
        if not bucket:
            return
        try:
            bucket.remove(item)
        except ValueError:
            pass
        if not bucket:
            index.pop(key, None)


class RuntimeAgentCoordinator:
    """Coordinate same-step agent decisions before they mutate runtime state."""

    def __init__(
        self,
        *,
        strategy: CoordinationStrategy | None = None,
        action_priorities: dict[str, float] | None = None,
        agent_priorities: dict[str, float] | None = None,
        resource_by_action: dict[str, str] | None = None,
    ) -> None:
        self.strategy = strategy or PriorityWinsStrategy()
        default_priorities = _canonicalize_action_map(PRIORITY_BY_ACTION)
        configured_priorities = _canonicalize_action_map(action_priorities or {})
        self.action_priorities = {**default_priorities, **configured_priorities}
        for action, priority in self.action_priorities.items():
            self.action_priorities[action] = normalize_priority(
                priority,
                error=f"priority for {action!r} must be a finite non-negative number",
            )
        self.agent_priorities = {
            str(agent_name): normalize_priority(
                priority,
                error=f"agent priority for {agent_name!r} must be a finite non-negative number",
            )
            for agent_name, priority in (agent_priorities or {}).items()
        }

        default_resources = _canonicalize_action_map(RESOURCE_BY_ACTION)
        configured_resources = _canonicalize_action_map(resource_by_action or {})
        self.resource_by_action = {**default_resources, **configured_resources}
        for action, resource in self.resource_by_action.items():
            if not isinstance(resource, str) or not resource.strip():
                raise ValueError(f"resource for {action!r} must be a non-empty string")

    def checkpoint_state(self) -> dict[str, Any]:
        """Return the versioned, behavior-affecting coordination configuration."""
        if (
            type(self.strategy) not in _BUILTIN_COORDINATION_STRATEGIES
            and "checkpoint_config" not in type(self.strategy).__dict__
        ):
            raise ValueError(
                f"Resume failed: custom coordination strategy {type(self.strategy).__name__} "
                "must implement checkpoint_config() explicitly"
            )
        strategy_config = self.strategy.checkpoint_config()
        if not isinstance(strategy_config, dict):
            raise ValueError(
                f"Resume failed: coordination strategy {type(self.strategy).__name__} "
                "must return a JSON-native dictionary from checkpoint_config()"
            )
        priorities = _canonicalize_action_map(self.action_priorities)
        resources = _canonicalize_action_map(self.resource_by_action)
        for action, priority in priorities.items():
            priorities[action] = normalize_priority(
                priority,
                error=f"priority for {action!r} must be a finite non-negative number",
            )
        for action, resource in resources.items():
            if not isinstance(resource, str) or not resource.strip():
                raise ValueError(f"resource for {action!r} must be a non-empty string")
        agent_priorities = {
            str(agent_name): normalize_priority(
                priority,
                error=f"agent priority for {agent_name!r} must be a finite non-negative number",
            )
            for agent_name, priority in self.agent_priorities.items()
        }
        return _normalize_json_mapping(
            {
                "schema_version": 1,
                "strategy": {
                    "class": _qualified_type_name(self.strategy),
                    "config": strategy_config,
                },
                "action_priorities": priorities,
                "agent_priorities": agent_priorities,
                "resource_by_action": resources,
            },
            "coordination checkpoint configuration",
        )

    def validate_checkpoint_state(
        self,
        saved: Any,
        *,
        has_agent_plan: bool = False,
        legacy_coordination: Any = None,
        saved_present: bool | None = None,
    ) -> None:
        """Fail closed when a checkpoint cannot prove coordinator compatibility."""
        if saved_present is None:
            saved_present = saved is not None
        if saved_present:
            normalized_saved = _normalize_json_mapping(saved, "coordination_state")
            if type(normalized_saved.get("schema_version")) is not int or normalized_saved["schema_version"] != 1:
                raise ValueError("Resume failed: unsupported coordination_state schema")
            expected = self.checkpoint_state()
            if _canonical_json(normalized_saved) != _canonical_json(expected):
                raise ValueError("Resume failed: RuntimeAgentCoordinator configuration does not match")
            return

        # Older sidecars did not store the coordinator. A direct/default
        # Runtime without an agent-plan node has no conflicting evidence and
        # retains the historical PriorityWins behavior.
        if not has_agent_plan:
            if self._is_default_checkpoint_configuration():
                return
            raise ValueError(
                "Resume failed: legacy checkpoint does not identify the RuntimeAgentCoordinator configuration"
            )

        if not self._uses_default_action_maps():
            raise ValueError(
                "Resume failed: legacy checkpoint cannot prove custom coordination action maps"
            )
        if type(self.strategy) not in _BUILTIN_COORDINATION_STRATEGIES:
            raise ValueError(
                "Resume failed: legacy checkpoint cannot prove custom coordination strategy identity"
            )
        if not isinstance(legacy_coordination, dict):
            raise ValueError("Resume failed: legacy agent plan has no coordination configuration")

        strategy_name = legacy_coordination.get("strategy")
        expected_name = type(self.strategy).__name__
        if strategy_name != expected_name:
            raise ValueError("Resume failed: legacy coordination strategy does not match")
        expected_strategy_config = _normalize_json_mapping(
            self.strategy.checkpoint_config(), "coordination strategy checkpoint_config"
        )
        if "strategy_config" not in legacy_coordination:
            # Older plan snapshots predate strategy_config. Only parameterless
            # strategies can be proven compatible without that fingerprint.
            if expected_strategy_config != {}:
                raise ValueError("Resume failed: legacy coordination strategy configuration is missing")
        else:
            legacy_strategy_config = _normalize_json_mapping(
                legacy_coordination["strategy_config"], "legacy coordination strategy_config"
            )
            default_merge_config = {"mergeable_actions": ["adjust_learning_rate"]}
            legacy_merge_default = (
                type(self.strategy) is MergeSameActionStrategy
                and legacy_strategy_config == {}
                and expected_strategy_config == default_merge_config
            )
            if (
                _canonical_json(legacy_strategy_config) != _canonical_json(expected_strategy_config)
                and not legacy_merge_default
            ):
                raise ValueError("Resume failed: legacy coordination strategy configuration does not match")

    def _uses_default_action_maps(self) -> bool:
        if self.agent_priorities:
            return False
        priorities = _canonicalize_action_map(self.action_priorities)
        resources = _canonicalize_action_map(self.resource_by_action)
        for action, priority in priorities.items():
            priorities[action] = normalize_priority(
                priority,
                error=f"priority for {action!r} must be a finite non-negative number",
            )
        for action, resource in resources.items():
            if not isinstance(resource, str) or not resource.strip():
                raise ValueError(f"resource for {action!r} must be a non-empty string")
        return (
            _canonical_json(priorities)
            == _canonical_json(_canonicalize_action_map(PRIORITY_BY_ACTION))
            and _canonical_json(resources)
            == _canonical_json(_canonicalize_action_map(RESOURCE_BY_ACTION))
        )

    def _is_default_checkpoint_configuration(self) -> bool:
        return type(self.strategy) is PriorityWinsStrategy and self._uses_default_action_maps()

    def _resolve_priority(self, agent: Any, agent_name: str, canonical: str) -> float:
        """Resolve intent priority: explicit agent map > agent attr > action map."""
        if agent_name in self.agent_priorities:
            return self.agent_priorities[agent_name]
        agent_priority = getattr(agent, "priority", None)
        if agent_priority is not None:
            try:
                return float(
                    normalize_priority(
                        float(agent_priority),
                        error=f"priority for agent {agent_name!r} must be a finite non-negative number",
                    )
                )
            except (TypeError, ValueError):
                pass
        return float(self.action_priorities.get(canonical, 0.5))

    def intent_for(
        self,
        *,
        agent: Any,
        decision: Any,
        step: int,
        observed_step: int | None = None,
        timeline_id: str | None = None,
    ) -> RuntimeAgentIntent:
        if not isinstance(decision, AgentDecision):
            raise TypeError("decision must be an AgentDecision")
        decision.validate()
        agent_name = str(getattr(agent, "name", agent.__class__.__name__))
        action = str(decision.action)
        canonical = canonical_action(action)
        if canonical == "adjust_learning_rate":
            payload = dict(decision.payload)
            payload["learning_rate"] = _normalize_learning_rate(payload.get("learning_rate"))
            decision = AgentDecision(
                action=decision.action,
                reason=decision.reason,
                payload=payload,
                execution_path=decision.execution_path,
            )
        min_lr = decision.payload.get("min_lr", getattr(agent, "min_lr", None))
        try:
            min_lr = float(min_lr) if min_lr is not None and isfinite(float(min_lr)) else None
        except (TypeError, ValueError):
            min_lr = None
        if min_lr is not None:
            min_lr = max(0.0, min_lr)
        return RuntimeAgentIntent(
            agent=agent,
            agent_name=agent_name,
            action=action,
            reason=str(decision.reason),
            payload=dict(decision.payload),
            step=step,
            decision=decision,
            priority=self._resolve_priority(agent, agent_name, canonical),
            resource=self.resource_by_action.get(canonical, canonical),
            observed_step=observed_step,
            min_lr=min_lr,
            timeline_id=timeline_id,
            contributors=(agent_name,),
        )

    def coordinate(self, intents: list[RuntimeAgentIntent]) -> RuntimeCoordinationResult:
        for intent in intents:
            intent.priority = normalize_priority(
                intent.priority,
                error="intent priority must be a finite non-negative number",
            )
            if canonical_action(intent.action) == "adjust_learning_rate":
                learning_rate = _normalize_learning_rate(intent.payload.get("learning_rate"))
                intent.payload = {**intent.payload, "learning_rate": learning_rate}
                if isinstance(intent.decision, AgentDecision):
                    decision_payload = {**intent.decision.payload, "learning_rate": learning_rate}
                    intent.decision = AgentDecision(
                        action=intent.action,
                        reason=intent.reason,
                        payload=decision_payload,
                        execution_path=intent.decision.execution_path,
                    )
        grouped: dict[str, list[RuntimeAgentIntent]] = {}
        for intent in intents:
            grouped.setdefault(intent.resource, []).append(intent)

        result = RuntimeCoordinationResult()
        for resource, items in grouped.items():
            if isinstance(self.strategy, (PriorityWinsStrategy, DeferLowPriorityStrategy)):
                # A composed agent can submit several ordered commands for one
                # resource. Treat that command sequence as one contender against
                # other agents, while retaining every leaf if its owner wins.
                by_owner: dict[int, list[RuntimeAgentIntent]] = {}
                for item in items:
                    by_owner.setdefault(id(item.agent), []).append(item)
                representatives = [owner_items[0] for owner_items in by_owner.values()]
                owner_resolution = _resolve_strategy(self.strategy, resource, representatives)
                selected_by_owner = {id(rep.agent): rep for rep in owner_resolution.selected}
                deferred_by_owner = {id(rep.agent): rep for rep in owner_resolution.deferred}
                resolved_deferrals = []
                for deferral in owner_resolution.deferrals:
                    deferred_owner_ids = {id(intent.agent) for intent in deferral.deferred}
                    resolved_deferrals.append(
                        RuntimeDeferral(
                            step=deferral.step,
                            resource=deferral.resource,
                            deferred=[item for item in items if id(item.agent) in deferred_owner_ids],
                            reason=deferral.reason,
                            minimum_priority=deferral.minimum_priority,
                            highest_priority=deferral.highest_priority,
                        )
                    )
                resolution = CoordinationResolution(
                    selected=[
                        _propagate_owner_provenance(item, selected_by_owner[id(item.agent)])
                        for item in items
                        if id(item.agent) in selected_by_owner
                    ],
                    deferred=[
                        _propagate_owner_provenance(item, deferred_by_owner[id(item.agent)])
                        for item in items
                        if id(item.agent) in deferred_by_owner
                    ],
                    merged=owner_resolution.merged,
                    conflicts=owner_resolution.conflicts,
                    deferrals=resolved_deferrals,
                )
                for conflict in resolution.conflicts:
                    blocked_owners = {id(intent.agent) for intent in conflict.blocked}
                    conflict.blocked = [item for item in items if id(item.agent) in blocked_owners]
            else:
                resolution = _resolve_strategy(self.strategy, resource, items)
            if type(self.strategy) not in _BUILTIN_COORDINATION_STRATEGIES:
                _validate_strategy_resolution(resource, items, resolution)
            resolution = _enforce_single_owner_per_resource(resource, resolution)
            result.selected.extend(resolution.selected)
            result.deferred.extend(resolution.deferred)
            result.merged.extend(resolution.merged)
            result.conflicts.extend(resolution.conflicts)
            result.deferrals.extend(resolution.deferrals)
        result = _enforce_hierarchical_resource_exclusivity(result, intents, self.strategy)
        result.selected = _preserve_agent_command_order(result.selected, intents)
        return result

