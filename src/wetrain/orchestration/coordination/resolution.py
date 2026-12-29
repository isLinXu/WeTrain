"""Strategy isolation, validation, and hierarchical resource exclusivity."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import fields, is_dataclass
from typing import Any, cast

from ...agents import AgentDecision
from ...governance.policy import canonical_action
from .strategies import (
    _BUILTIN_COORDINATION_STRATEGIES,
    CoordinationStrategy,
    PriorityWinsStrategy,
)
from .types import (
    CoordinationResolution,
    RuntimeAgentIntent,
    RuntimeConflict,
    RuntimeCoordinationResult,
    RuntimeDeferral,
    normalize_priority,
    overlapping_resource_scope,
)


def _validate_strategy_resolution(
    resource: str,
    submitted: list[RuntimeAgentIntent],
    resolution: Any,
    *,
    allow_candidate_resource_paths: bool = False,
) -> None:
    """Fail closed on malformed custom strategy output before any apply side effect."""
    if not isinstance(resolution, CoordinationResolution):
        raise TypeError("CoordinationStrategy.resolve must return CoordinationResolution")
    if not isinstance(resource, str) or not resource.strip():
        raise ValueError("coordination resource must be a non-empty string")

    owner_ids = {id(intent.agent) for intent in submitted}
    submitted_ids = {id(intent) for intent in submitted}
    submitted_resources = {intent.resource for intent in submitted}
    validated_intent_ids: set[int] = set()

    def validate_intent(intent: Any, label: str) -> None:
        if not isinstance(intent, RuntimeAgentIntent):
            raise TypeError(f"coordination strategy {label} entries must be RuntimeAgentIntent")
        if id(intent) in validated_intent_ids:
            return
        if id(intent.agent) not in owner_ids:
            raise ValueError(f"coordination strategy {label} contains an Agent outside the candidate set")
        if (
            intent.resource not in submitted_resources
            if allow_candidate_resource_paths
            else intent.resource != resource
        ):
            raise ValueError(f"coordination strategy {label} changed the resource scope")
        if not isinstance(intent.action, str) or not intent.action.strip():
            raise ValueError(f"coordination strategy {label} action must be a non-empty string")
        if not isinstance(intent.reason, str):
            raise TypeError(f"coordination strategy {label} reason must be a string")
        if intent.decision is not None and not isinstance(intent.decision, AgentDecision):
            raise TypeError(f"coordination strategy {label} decision must be an AgentDecision")
        if not isinstance(intent.payload, dict):
            raise TypeError(f"coordination strategy {label} payload must be a dictionary")
        if isinstance(intent.decision, AgentDecision):
            intent.decision.validate()
            if canonical_action(intent.action) != canonical_action(intent.decision.action):
                raise ValueError(f"coordination strategy {label} action and decision do not match")
            if intent.payload != intent.decision.payload:
                raise ValueError(f"coordination strategy {label} payload differs from its executable decision")
            if intent.reason != intent.decision.reason:
                raise ValueError(f"coordination strategy {label} reason differs from its executable decision")
        intent.priority = normalize_priority(
            intent.priority,
            error=f"coordination strategy {label} priority must be finite and non-negative",
        )
        validated_intent_ids.add(id(intent))

    for intent in submitted:
        validate_intent(intent, "input")

    collections = (
        ("selected", resolution.selected),
        ("deferred", resolution.deferred),
        ("merged", resolution.merged),
    )
    for label, values in collections:
        if not isinstance(values, list):
            raise TypeError(f"CoordinationResolution.{label} must be a list")
        for intent in values:
            validate_intent(intent, label)
        ids = [id(intent) for intent in values]
        if len(ids) != len(set(ids)):
            raise ValueError(f"coordination strategy returned a duplicate {label} intent")

    selected_ids = {id(intent) for intent in resolution.selected}
    deferred_ids = {id(intent) for intent in resolution.deferred}
    merged_ids = {id(intent) for intent in resolution.merged}
    if selected_ids & deferred_ids:
        raise ValueError("coordination strategy cannot select and defer the same intent")
    known_ids = submitted_ids | selected_ids | deferred_ids | merged_ids
    conflict_blocked_ids: set[int] = set()
    if not isinstance(resolution.conflicts, list):
        raise TypeError("CoordinationResolution.conflicts must be a list")
    for conflict in resolution.conflicts:
        if not isinstance(conflict, RuntimeConflict):
            raise TypeError("CoordinationResolution.conflicts entries must be RuntimeConflict")
        if conflict.resource != resource:
            raise ValueError("coordination strategy conflict changed the resource scope")
        validate_intent(conflict.selected, "conflict selected")
        if id(conflict.selected) not in known_ids:
            raise ValueError("coordination strategy conflict references an unknown selected intent")
        if id(conflict.selected) not in selected_ids | merged_ids:
            raise ValueError("coordination strategy conflict winner is not present in selected or merged intents")
        if not isinstance(conflict.blocked, list):
            raise TypeError("RuntimeConflict.blocked must be a list")
        blocked_ids = [id(intent) for intent in conflict.blocked]
        if len(blocked_ids) != len(set(blocked_ids)):
            raise ValueError("coordination strategy returned duplicate conflict-blocked intents")
        for intent in conflict.blocked:
            validate_intent(intent, "conflict blocked")
            if id(intent) not in known_ids:
                raise ValueError("coordination strategy conflict references an unknown blocked intent")
            if id(intent) in selected_ids:
                raise ValueError("coordination strategy cannot mark an executable intent as conflict-blocked")
            conflict_blocked_ids.add(id(intent))

    if not isinstance(resolution.deferrals, list):
        raise TypeError("CoordinationResolution.deferrals must be a list")
    for deferral in resolution.deferrals:
        if not isinstance(deferral, RuntimeDeferral):
            raise TypeError("CoordinationResolution.deferrals entries must be RuntimeDeferral")
        if deferral.resource != resource:
            raise ValueError("coordination strategy deferral changed the resource scope")
        if not isinstance(deferral.reason, str) or not deferral.reason.strip():
            raise ValueError("coordination strategy deferral reason must be non-empty")
        normalize_priority(
            deferral.minimum_priority,
            error="coordination strategy deferral minimum_priority must be finite and non-negative",
        )
        normalize_priority(
            deferral.highest_priority,
            error="coordination strategy deferral highest_priority must be finite and non-negative",
        )
        if not isinstance(deferral.deferred, list):
            raise TypeError("RuntimeDeferral.deferred must be a list")
        for intent in deferral.deferred:
            validate_intent(intent, "deferral")
            if id(intent) not in deferred_ids:
                raise ValueError("coordination strategy deferral references an intent not marked deferred")

    accounted_ids = selected_ids | deferred_ids | conflict_blocked_ids
    missing_ids = submitted_ids - accounted_ids
    if missing_ids:
        raise ValueError(
            "coordination strategy omitted input intents without selecting, deferring, or conflict-blocking them"
        )


def _resolve_strategy(
    strategy: CoordinationStrategy,
    resource: str,
    intents: list[RuntimeAgentIntent],
) -> CoordinationResolution:
    """Run custom arbitration on detached candidates and restore source identity."""
    if type(strategy) in _BUILTIN_COORDINATION_STRATEGIES:
        return strategy.resolve(resource, intents)

    detached = [_copy_intent_for_strategy(intent) for intent in intents]
    source_by_detached_id = {id(copy): source for source, copy in zip(intents, detached, strict=True)}
    resolution = strategy.resolve(resource, detached)
    if not _candidate_intents_unchanged(intents, detached):
        raise ValueError(
            "CoordinationStrategy.resolve must not mutate submitted intents; "
            "return a new intent when synthesizing a merged decision"
        )
    return _restore_candidate_identity(resolution, source_by_detached_id)


def _copy_intent_for_strategy(intent: RuntimeAgentIntent) -> RuntimeAgentIntent:
    try:
        memo = {id(intent.agent): intent.agent}
        payload = deepcopy(intent.payload, memo)
        decision = deepcopy(intent.decision, memo)
        return RuntimeAgentIntent(
            agent=intent.agent,
            agent_name=intent.agent_name,
            action=intent.action,
            reason=intent.reason,
            payload=payload,
            step=intent.step,
            decision=decision,
            priority=intent.priority,
            resource=intent.resource,
            observed_step=intent.observed_step,
            min_lr=intent.min_lr,
            timeline_id=intent.timeline_id,
            contributors=intent.contributors,
        )
    except Exception as exc:  # noqa: BLE001
        raise TypeError("Custom coordination strategies require copyable intent data") from exc


def _candidate_intents_unchanged(
    sources: list[RuntimeAgentIntent],
    detached: list[RuntimeAgentIntent],
) -> bool:
    fields_to_compare = (
        "agent_name", "action", "reason", "payload", "step", "decision", "priority", "resource",
        "observed_step", "min_lr", "timeline_id", "contributors",
    )
    for source, copy in zip(sources, detached, strict=True):
        if source.agent is not copy.agent:
            return False
        for name in fields_to_compare:
            if not _same_snapshot_value(getattr(source, name), getattr(copy, name)):
                return False
    return True


def _restore_candidate_identity(
    resolution: Any,
    source_by_detached_id: dict[int, RuntimeAgentIntent],
) -> CoordinationResolution:
    if not isinstance(resolution, CoordinationResolution):
        return cast(CoordinationResolution, resolution)

    def source_intent(intent: Any) -> Any:
        return source_by_detached_id.get(id(intent), intent)

    for name in ("selected", "deferred", "merged"):
        values = getattr(resolution, name)
        if isinstance(values, list):
            setattr(resolution, name, [source_intent(intent) for intent in values])
    if isinstance(resolution.conflicts, list):
        for conflict in resolution.conflicts:
            if isinstance(conflict, RuntimeConflict):
                conflict.selected = source_intent(conflict.selected)
                if isinstance(conflict.blocked, list):
                    conflict.blocked = [source_intent(intent) for intent in conflict.blocked]
    if isinstance(resolution.deferrals, list):
        for deferral in resolution.deferrals:
            if isinstance(deferral, RuntimeDeferral) and isinstance(deferral.deferred, list):
                deferral.deferred = [source_intent(intent) for intent in deferral.deferred]
    return resolution


def _same_snapshot_value(left: Any, right: Any) -> bool:
    if left is right:
        return True
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return tuple(left) == tuple(right) and all(
            key in right and _same_snapshot_value(value, right[key]) for key, value in left.items()
        )
    if isinstance(left, (list, tuple)):
        return len(left) == len(right) and all(
            _same_snapshot_value(a, b) for a, b in zip(left, right, strict=True)
        )
    if is_dataclass(left) and not isinstance(left, type):
        return all(
            _same_snapshot_value(getattr(left, item.name), getattr(right, item.name))
            for item in fields(left)
        )
    try:
        result = left == right
    except Exception:  # noqa: BLE001
        return False
    if isinstance(result, bool):
        return result
    reduce = getattr(result, "all", None)
    if callable(reduce):
        try:
            result = reduce()
        except Exception:  # noqa: BLE001
            return False
    item = getattr(result, "item", None)
    if callable(item):
        try:
            result = item()
        except Exception:  # noqa: BLE001
            return False
    try:
        return bool(result)
    except Exception:  # noqa: BLE001
        return False


def _propagate_owner_provenance(
    item: RuntimeAgentIntent,
    representative: RuntimeAgentIntent,
) -> RuntimeAgentIntent:
    """Carry strategy-approved provenance across an owner's command bundle."""
    if item is representative:
        return representative
    item.step = representative.step
    item.observed_step = representative.observed_step
    item.timeline_id = representative.timeline_id
    return item


def _preserve_agent_command_order(
    selected: list[RuntimeAgentIntent],
    submitted: list[RuntimeAgentIntent],
) -> list[RuntimeAgentIntent]:
    """Keep each agent's composed command order while honoring ready priorities."""
    if len(selected) < 2:
        return list(selected)
    submitted_order = {id(intent): index for index, intent in enumerate(submitted)}
    remaining = list(selected)
    ordered: list[RuntimeAgentIntent] = []
    while remaining:
        ready = [
            intent
            for intent in remaining
            if not any(
                other.agent is intent.agent
                and submitted_order.get(id(other), float("inf"))
                < submitted_order.get(id(intent), float("inf"))
                for other in remaining
            )
        ]
        if not ready:
            ready = remaining
        chosen = min(
            ready,
            key=lambda intent: (
                -intent.priority,
                intent.agent_name,
                intent.action,
                submitted_order.get(id(intent), float("inf")),
            ),
        )
        ordered.append(chosen)
        remaining.remove(chosen)
    return ordered


def _enforce_single_owner_per_resource(
    resource: str,
    resolution: CoordinationResolution,
) -> CoordinationResolution:
    """Prevent a strategy from scheduling competing owners onto one resource.

    One composed Agent may intentionally emit an ordered command bundle for a
    shared resource. Independent Agents cannot both mutate that resource in a
    single step unless a strategy first reduces them to one merged intent.
    """
    by_owner: dict[int, list[RuntimeAgentIntent]] = {}
    for intent in resolution.selected:
        by_owner.setdefault(id(intent.agent), []).append(intent)
    if len(by_owner) <= 1:
        return resolution

    representatives = [intents[0] for intents in by_owner.values()]
    priority_resolution = PriorityWinsStrategy().resolve(resource, representatives)
    winner = priority_resolution.selected[0]
    winner_id = id(winner.agent)
    deferred = [intent for intent in resolution.selected if id(intent.agent) != winner_id]
    resolution.selected = [intent for intent in resolution.selected if id(intent.agent) == winner_id]
    existing_ids = {id(intent) for intent in resolution.deferred}
    resolution.deferred.extend(intent for intent in deferred if id(intent) not in existing_ids)
    resolution.conflicts.append(
        RuntimeConflict(
            step=winner.step,
            resource=resource,
            selected=winner,
            blocked=deferred,
        )
    )
    return resolution


def _enforce_hierarchical_resource_exclusivity(
    result: RuntimeCoordinationResult,
    submitted: list[RuntimeAgentIntent],
    strategy: CoordinationStrategy,
) -> RuntimeCoordinationResult:
    """Arbitrate parent/child resource paths after exact-resource strategies.

    For example, replacing ``optimizer`` overlaps with controls under
    ``optimizer.*``. Sibling paths such as ``optimizer.learning_rate`` and
    ``optimizer.scheduler`` remain independently writable.
    """
    if len(result.selected) < 2:
        return result
    if type(strategy) not in _BUILTIN_COORDINATION_STRATEGIES:
        return _resolve_hierarchical_conflicts_with_strategy(result, submitted, strategy)

    submitted_order = {id(intent): index for index, intent in enumerate(submitted)}
    ranked = sorted(
        enumerate(result.selected),
        key=lambda pair: (
            -pair[1].priority,
            submitted_order.get(id(pair[1]), len(submitted) + pair[0]),
        ),
    )
    selected: list[RuntimeAgentIntent] = []
    deferred: list[RuntimeAgentIntent] = []
    for _index, intent in ranked:
        blockers = [
            candidate
            for candidate in selected
            if candidate.agent is not intent.agent
            and overlapping_resource_scope(candidate.resource, intent.resource) is not None
        ]
        if not blockers:
            selected.append(intent)
            continue
        deferred.append(intent)
        blocker = blockers[0]
        scope = overlapping_resource_scope(blocker.resource, intent.resource)
        assert scope is not None
        result.conflicts.append(
            RuntimeConflict(
                step=blocker.step,
                resource=scope,
                selected=blocker,
                blocked=[intent],
            )
        )

    result.selected = selected
    existing_ids = {id(intent) for intent in result.deferred}
    result.deferred.extend(intent for intent in deferred if id(intent) not in existing_ids)
    return result


def _resolve_hierarchical_conflicts_with_strategy(
    result: RuntimeCoordinationResult,
    submitted: list[RuntimeAgentIntent],
    strategy: CoordinationStrategy,
) -> RuntimeCoordinationResult:
    """Let custom arbitration resolve parent/child overlaps without blocking siblings."""
    original_order = {id(intent): index for index, intent in enumerate(result.selected)}
    source_order = {id(intent): index for index, intent in enumerate(submitted)}
    pending = list(result.selected)

    def order(intent: RuntimeAgentIntent) -> tuple[int, int]:
        return (
            source_order.get(id(intent), len(submitted)),
            original_order.get(id(intent), len(original_order)),
        )

    while True:
        pending.sort(key=order)
        pair: tuple[RuntimeAgentIntent, RuntimeAgentIntent, str] | None = None
        for index, left in enumerate(pending):
            for right in pending[index + 1 :]:
                if left.agent is right.agent:
                    continue
                scope = overlapping_resource_scope(left.resource, right.resource)
                if scope is not None:
                    pair = (left, right, scope)
                    break
            if pair is not None:
                break
        if pair is None:
            break

        left, right, scope = pair
        resolution = _resolve_strategy(strategy, scope, [left, right])
        _validate_strategy_resolution(
            scope,
            [left, right],
            resolution,
            allow_candidate_resource_paths=True,
        )
        if len(resolution.selected) > 1:
            raise ValueError(
                "coordination strategy must select at most one intent for overlapping resource paths"
            )

        pending = [intent for intent in pending if intent is not left and intent is not right]
        pending.extend(resolution.selected)
        result.deferred.extend(
            intent for intent in resolution.deferred if id(intent) not in {id(item) for item in result.deferred}
        )
        result.merged.extend(resolution.merged)
        result.conflicts.extend(resolution.conflicts)
        result.deferrals.extend(resolution.deferrals)

    result.selected = pending
    return result

