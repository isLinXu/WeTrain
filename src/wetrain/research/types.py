from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field
from typing import Any

from ..core.runtime_types import RuntimeResult


@dataclass(slots=True)
class ResearchQuestion:
    text: str
    primary_metric: str = "loss"
    direction: str = "min"
    target: float | None = None
    selection_metric: str = "metric"
    constraints: dict[str, Any] = field(default_factory=dict)
    tags: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.direction not in {"min", "max"}:
            raise ValueError("ResearchQuestion.direction must be 'min' or 'max'.")
        if not self.primary_metric:
            raise ValueError("ResearchQuestion.primary_metric must not be empty.")
        if not self.selection_metric:
            raise ValueError("ResearchQuestion.selection_metric must not be empty.")

    def reached(self, value: float | None) -> bool:
        if value is None or self.target is None:
            return False
        if self.direction == "min":
            return value <= self.target
        return value >= self.target

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class ResearchHypothesis:
    id: str
    statement: str
    rationale: str = ""
    variables: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class ResearchProposal:
    id: str
    hypothesis: ResearchHypothesis
    variant: dict[str, Any]
    rationale: str = ""
    priority: float = 0.5
    risk: str = "low"
    round_index: int = 0
    approved: bool | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "hypothesis": self.hypothesis.to_dict(),
            "variant": dict(self.variant),
            "rationale": self.rationale,
            "priority": self.priority,
            "risk": self.risk,
            "round_index": self.round_index,
            "approved": self.approved,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_variant(
        cls,
        *,
        proposal_id: str,
        variant: Mapping[str, Any],
        hypothesis: str,
        rationale: str = "",
        priority: float = 0.5,
        risk: str = "low",
        round_index: int = 0,
        approved: bool | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> "ResearchProposal":
        return cls(
            id=proposal_id,
            hypothesis=ResearchHypothesis(
                id=f"{proposal_id}:hypothesis",
                statement=hypothesis,
                variables=dict(variant),
            ),
            variant=dict(variant),
            rationale=rationale,
            priority=priority,
            risk=risk,
            round_index=round_index,
            approved=approved,
            metadata=dict(metadata or {}),
        )


@dataclass(slots=True)
class ResearchRunResult:
    proposal_id: str
    label: str
    variant: dict[str, Any]
    metric: float | None
    status: str
    round_index: int = 0
    best_metric: float | None = None
    artifact_manifest: str | None = None
    readiness_ready: bool | None = None
    readiness_score: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class ResearchFinding:
    question: ResearchQuestion
    summary: str
    best_proposal_id: str | None
    best_metric: float | None
    evidence: list[str] = field(default_factory=list)
    next_actions: list[str] = field(default_factory=list)
    confidence: str = "medium"

    def to_dict(self) -> dict[str, Any]:
        return {
            "question": self.question.to_dict(),
            "summary": self.summary,
            "best_proposal_id": self.best_proposal_id,
            "best_metric": self.best_metric,
            "evidence": list(self.evidence),
            "next_actions": list(self.next_actions),
            "confidence": self.confidence,
        }


@dataclass(slots=True)
class ResearchContext:
    question: ResearchQuestion
    round_index: int
    completed_runs: list[ResearchRunResult]
    best_run: ResearchRunResult | None
    similar_experiments: list[dict[str, Any]] = field(default_factory=list)


ResearchRunner = Callable[[ResearchProposal], ResearchRunResult | RuntimeResult | Mapping[str, Any]]
ResearchProposalGenerator = Callable[[ResearchContext], list[ResearchProposal]]
