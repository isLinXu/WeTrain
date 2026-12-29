"""Agent-combination recommendations grounded in persisted outcomes."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from ..memory.outcome import MutationOutcome
from ..memory.task_profile import TaskProfile


@dataclass(slots=True)
class AgentRecommendation:
    agent_name: str
    score: float
    evidence: int
    actions: tuple[str, ...]


class AgentComposer:
    """Rank a supplied agent pool using similar historical outcomes.

    Selection remains constrained to agents the caller already configured;
    Composer never creates an unknown or unapproved mutation capability.
    """

    def __init__(self, agents: Sequence[Any] = ()) -> None:
        self.agents = list(agents)
        self.last_recommendations: list[AgentRecommendation] = []

    def recommend(
        self,
        task_profile: TaskProfile,
        memory: Any,
        *,
        agents: Sequence[Any] | None = None,
        top_k: int = 3,
    ) -> list[Any]:
        pool = list(agents) if agents is not None else list(self.agents)
        if top_k <= 0 or not pool:
            self.last_recommendations = []
            return []

        outcomes = self._outcomes_with_similarity(task_profile, memory)
        score_by_agent: dict[str, float] = {self._name(agent): 0.0 for agent in pool}
        evidence_by_agent: dict[str, int] = {self._name(agent): 0 for agent in pool}
        actions_by_agent: dict[str, set[str]] = {self._name(agent): set() for agent in pool}
        for outcome, profile_similarity in outcomes:
            if outcome.agent_name not in score_by_agent:
                continue
            if profile_similarity <= 0.0:
                continue
            score_by_agent[outcome.agent_name] += outcome.reward * profile_similarity
            evidence_by_agent[outcome.agent_name] += 1
            actions_by_agent[outcome.agent_name].add(outcome.action)

        ranked = sorted(
            pool,
            key=lambda agent: (score_by_agent[self._name(agent)], evidence_by_agent[self._name(agent)]),
            reverse=True,
        )
        selected: list[Any] = []
        occupied_actions: set[str] = set()
        for agent in ranked:
            name = self._name(agent)
            actions = actions_by_agent[name]
            # Historical collisions are treated as non-complementary.  Agents
            # without history remain eligible so a cold start is still useful.
            if actions and actions <= occupied_actions:
                continue
            selected.append(agent)
            occupied_actions.update(actions)
            if len(selected) >= top_k:
                break

        self.last_recommendations = [
            AgentRecommendation(
                agent_name=self._name(agent),
                score=score_by_agent[self._name(agent)],
                evidence=evidence_by_agent[self._name(agent)],
                actions=tuple(sorted(actions_by_agent[self._name(agent)])),
            )
            for agent in selected
        ]
        return selected

    @staticmethod
    def _name(agent: Any) -> str:
        return str(getattr(agent, "name", agent.__class__.__name__))

    @staticmethod
    def _outcomes(memory: Any) -> list[MutationOutcome]:
        outcomes = getattr(memory, "outcomes", None)
        if callable(outcomes):
            return list(outcomes())
        return []

    @staticmethod
    def _outcomes_with_similarity(
        task_profile: TaskProfile,
        memory: Any,
    ) -> list[tuple[MutationOutcome, float]]:
        contextual = getattr(memory, "outcomes_with_records", None)
        if callable(contextual):
            results: list[tuple[MutationOutcome, float]] = []
            for outcome, record in contextual():
                if not isinstance(outcome, MutationOutcome):
                    continue
                tags = record.get("tags", {}) if isinstance(record, Mapping) else {}
                raw_profile = tags.get("task_profile") if isinstance(tags, Mapping) else None
                similarity = 1.0
                if isinstance(raw_profile, Mapping):
                    try:
                        similarity = task_profile.similarity(TaskProfile.from_dict(dict(raw_profile)))
                    except (TypeError, ValueError):
                        # Older or partially written records without a valid
                        # profile retain the historical, unweighted evidence.
                        similarity = 1.0
                results.append((outcome, similarity))
            return results
        return [(outcome, 1.0) for outcome in AgentComposer._outcomes(memory)]
