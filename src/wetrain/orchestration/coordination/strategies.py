"""Built-in multi-agent conflict resolution strategies."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from ...agents import AgentDecision
from ...governance.policy import canonical_action
from .types import (
    CoordinationResolution,
    RuntimeAgentIntent,
    RuntimeConflict,
    RuntimeDeferral,
    _normalize_learning_rate,
    normalize_priority,
)


class CoordinationStrategy(ABC):
    """Resolve intents that compete for the same or overlapping resource paths."""

    def checkpoint_config(self) -> dict[str, Any] | None:
        """Return static JSON configuration required to reproduce decisions.

        Returning ``None`` means that checkpoint recovery cannot establish
        whether this strategy will make the same decisions after resume.
        Custom strategies should return constructor-level configuration and
        remain stateless between calls; dynamic strategy state is not restored.
        """
        return None

    @abstractmethod
    def resolve(self, resource: str, intents: list[RuntimeAgentIntent]) -> CoordinationResolution:
        """Return selected/deferred intents and account for every loser.

        ``resource`` is the exact resource or common parent scope being
        arbitrated. For hierarchical conflicts, candidates can retain distinct
        child/parent resource paths while sharing that scope. Treat submitted
        intents as read-only. A strategy may synthesize a
        merged intent, but it must preserve an owner from the current candidate
        set, keep the intent and decision payloads aligned when a decision is
        present, and report every omitted input as deferred or conflict-blocked.
        This keeps custom arbitration auditable and prevents duplicate or
        foreign writes from entering the apply phase.
        """
        raise NotImplementedError


class PriorityWinsStrategy(CoordinationStrategy):
    """Default behavior: the highest-priority intent wins a shared resource."""

    def checkpoint_config(self) -> dict[str, Any]:
        return {}

    def resolve(self, resource: str, intents: list[RuntimeAgentIntent]) -> CoordinationResolution:
        if len(intents) <= 1:
            return CoordinationResolution(selected=list(intents))
        ranked_pairs = sorted(
            enumerate(intents),
            key=lambda pair: (pair[1].priority, -pair[0]),
            reverse=True,
        )
        winner = ranked_pairs[0][1]
        blocked = [intent for _, intent in ranked_pairs[1:]]
        return CoordinationResolution(
            selected=[winner],
            conflicts=[
                RuntimeConflict(
                    step=winner.step,
                    resource=resource,
                    selected=winner,
                    blocked=blocked,
                )
            ],
        )


class MergeSameActionStrategy(CoordinationStrategy):
    """Merge compatible proposals, then arbitrate every contender per resource."""

    mergeable_actions = {"adjust_learning_rate"}

    def checkpoint_config(self) -> dict[str, Any]:
        actions = sorted({canonical_action(action) for action in self.mergeable_actions})
        return {"mergeable_actions": actions}

    def resolve(self, resource: str, intents: list[RuntimeAgentIntent]) -> CoordinationResolution:
        if len(intents) <= 1:
            return CoordinationResolution(selected=list(intents))

        resolution = CoordinationResolution()
        by_owner: dict[int, list[tuple[int, RuntimeAgentIntent]]] = {}
        for index, intent in enumerate(intents):
            by_owner.setdefault(id(intent.agent), []).append((index, intent))

        mergeable_by_action: dict[str, list[tuple[int, RuntimeAgentIntent]]] = {}
        candidate_entries: list[tuple[int, RuntimeAgentIntent, list[RuntimeAgentIntent], bool]] = []
        for owner_intents in by_owner.values():
            if len(owner_intents) == 1:
                index, intent = owner_intents[0]
                action = canonical_action(intent.action)
                if action in self.mergeable_actions:
                    mergeable_by_action.setdefault(action, []).append((index, intent))
                    continue
            else:
                # A composed agent's same-resource commands are an ordered
                # bundle, so competitors arbitrate against the bundle's first
                # command and the winning owner retains every leaf.
                index = owner_intents[0][0]
                representative = owner_intents[0][1]
                candidate_entries.append((index, representative, [item for _, item in owner_intents], False))
                continue

            index, intent = owner_intents[0]
            candidate_entries.append((index, intent, [intent], False))

        for group in mergeable_by_action.values():
            group.sort(key=lambda pair: pair[0])
            source_intents = [intent for _, intent in group]
            if len(group) > 1:
                candidate = self._merge_learning_rate_intents(source_intents)
                is_merged = True
                resolution.merged.append(candidate)
            else:
                candidate = source_intents[0]
                is_merged = False
            candidate_entries.append((group[0][0], candidate, source_intents, is_merged))

        candidate_entries.sort(key=lambda entry: entry[0])
        candidates = [candidate for _, candidate, _, _ in candidate_entries]
        sources_by_candidate: dict[int, list[RuntimeAgentIntent]] = {}
        merged_candidates: set[int] = set()
        for _, candidate, source_intents, is_merged in candidate_entries:
            sources_by_candidate[id(candidate)] = source_intents
            if is_merged:
                merged_candidates.add(id(candidate))

        # Same-resource actions are mutually exclusive even when they differ.
        # First merge only compatible actions, then let priority arbitrate all
        # resulting resource contenders together.
        ranked = PriorityWinsStrategy().resolve(resource, candidates)
        winner = ranked.selected[0]
        resolution.selected = (
            [winner]
            if id(winner) in merged_candidates
            else sources_by_candidate[id(winner)]
        )
        if id(winner) in merged_candidates:
            resolution.conflicts.append(
                RuntimeConflict(
                    step=winner.step,
                    resource=resource,
                    selected=winner,
                    blocked=sources_by_candidate[id(winner)],
                )
            )
        if ranked.conflicts:
            blocked = [
                source
                for candidate in ranked.conflicts[0].blocked
                for source in sources_by_candidate[id(candidate)]
            ]
            resolution.conflicts.append(
                RuntimeConflict(
                    step=winner.step,
                    resource=resource,
                    selected=winner,
                    blocked=blocked,
                )
            )
        return resolution

    def _merge_learning_rate_intents(self, intents: list[RuntimeAgentIntent]) -> RuntimeAgentIntent:
        learning_rates = [_normalize_learning_rate(intent.payload.get("learning_rate")) for intent in intents]
        max_priority = max(intent.priority for intent in intents)
        if max_priority > 0:
            weights = [intent.priority / max_priority for intent in intents]
            total_weight = sum(weights)
            merged_priority = total_weight / len(intents) * max_priority
            weighted_lr = sum(
                learning_rate * weight
                for learning_rate, weight in zip(learning_rates, weights, strict=True)
            ) / total_weight
        else:
            # Zero-priority proposals still have an equal-weight merge instead
            # of silently collapsing the proposed learning rate to zero.
            weighted_lr = sum(learning_rates) / len(intents)
            merged_priority = 0.0
        floors = [intent.min_lr for intent in intents if intent.min_lr is not None]
        min_lr = max(floors, default=0.0)
        weighted_lr = max(min_lr, weighted_lr)
        template = intents[0]
        timelines = {intent.timeline_id for intent in intents}
        observed_steps = [intent.observed_step for intent in intents if intent.observed_step is not None]
        reason = " | ".join(f"{intent.agent_name}: {intent.reason}" for intent in intents)
        payload = {"learning_rate": weighted_lr}
        decision = AgentDecision(
            action="adjust_learning_rate",
            reason=f"[merged] {reason}",
            payload=payload,
            execution_path=getattr(template.decision, "execution_path", ()),
        )
        return RuntimeAgentIntent(
            agent=template.agent,
            agent_name="+".join(intent.agent_name for intent in intents),
            action="adjust_learning_rate",
            reason=f"[merged] {reason}",
            payload=payload,
            step=template.step,
            decision=decision,
            priority=merged_priority,
            resource=template.resource,
            observed_step=min(observed_steps) if observed_steps else None,
            min_lr=min_lr if floors else None,
            timeline_id=template.timeline_id if len(timelines) == 1 else None,
            contributors=tuple(
                name
                for intent in intents
                for name in (intent.contributors or (intent.agent_name,))
            ),
        )


class DeferLowPriorityStrategy(CoordinationStrategy):
    """Apply only the top intent when it meets a minimum priority threshold.

    Below the threshold, all same-resource intents are deferred and no owner is
    selected. The threshold prevents a low-priority action from winning merely
    because it is the least-low candidate in a conflict set.
    """

    def __init__(self, min_priority: float = 0.5) -> None:
        self.min_priority = normalize_priority(
            min_priority,
            error="min_priority must be a finite non-negative number",
        )

    def checkpoint_config(self) -> dict[str, Any]:
        return {"min_priority": self.min_priority}

    def resolve(self, resource: str, intents: list[RuntimeAgentIntent]) -> CoordinationResolution:
        if not intents:
            return CoordinationResolution()
        ranked = sorted(
            enumerate(intents),
            key=lambda pair: (pair[1].priority, -pair[0]),
            reverse=True,
        )
        winner = ranked[0][1]
        if winner.priority < self.min_priority:
            deferred = list(intents)
            return CoordinationResolution(
                deferred=deferred,
                deferrals=[
                    RuntimeDeferral(
                        step=winner.step,
                        resource=resource,
                        deferred=deferred,
                        reason="priority_below_minimum",
                        minimum_priority=self.min_priority,
                        highest_priority=winner.priority,
                    )
                ],
            )

        blocked = [intent for _, intent in ranked[1:]]
        conflicts = []
        if blocked:
            conflicts.append(
                RuntimeConflict(
                    step=winner.step,
                    resource=resource,
                    selected=winner,
                    blocked=blocked,
                )
            )
        return CoordinationResolution(
            selected=[winner],
            deferred=blocked,
            conflicts=conflicts,
        )


_BUILTIN_COORDINATION_STRATEGIES = (
    PriorityWinsStrategy,
    MergeSameActionStrategy,
    DeferLowPriorityStrategy,
)
