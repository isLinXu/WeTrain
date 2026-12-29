"""Readiness issue model, scoring, and shared action classifications.

This module owns the *result* side of production-readiness analysis: the issue
and report dataclasses, the action-category constants that checks classify
against, and the :class:`ReadinessScoringMixin` helpers that accumulate issues
and compute the final score. The check logic lives in
:mod:`wetrain.readiness_checks`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from ..governance import INTERVENTION_REQUIRED_ACTIONS

MUTATING_ACTIONS = INTERVENTION_REQUIRED_ACTIONS
HIGH_RISK_ACTIONS = {
    "switch_optimizer",
    "freeze_modules",
    "unfreeze_modules",
    "inject_lora",
    "remove_lora",
}
SHARDED_BACKEND_MUTATION_ACTIONS = {
    "switch_optimizer",
    "freeze_modules",
    "unfreeze_modules",
    "inject_lora",
    "remove_lora",
}
LLM_AGENT_NAMES = {"llm-advisor-agent"}


@dataclass(slots=True)
class ProductionReadinessIssue:
    severity: str
    code: str
    message: str
    recommendation: str
    context: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class ProductionReadinessReport:
    target: str
    ready: bool
    score: int
    issues: list[ProductionReadinessIssue] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "ready": self.ready,
            "score": self.score,
            "issues": [issue.to_dict() for issue in self.issues],
            "summary": self.summary(),
        }

    def summary(self) -> dict[str, int]:
        counts = {"error": 0, "warning": 0, "info": 0}
        for issue in self.issues:
            counts[issue.severity] = counts.get(issue.severity, 0) + 1
        return counts


class ReadinessScoringMixin:
    """Issue accumulation, scoring, and small shared predicates."""

    def _report(self, target: str, issues: list[ProductionReadinessIssue]) -> ProductionReadinessReport:
        error_count = sum(1 for issue in issues if issue.severity == "error")
        warning_count = sum(1 for issue in issues if issue.severity == "warning")
        score = max(0, 100 - (error_count * 30) - (warning_count * 8))
        return ProductionReadinessReport(
            target=target,
            ready=error_count == 0,
            score=score,
            issues=issues,
        )

    def _add(
        self,
        issues: list[ProductionReadinessIssue],
        severity: str,
        code: str,
        message: str,
        recommendation: str,
        **context: Any,
    ) -> None:
        issues.append(
            ProductionReadinessIssue(
                severity=severity,
                code=code,
                message=message,
                recommendation=recommendation,
                context={key: value for key, value in context.items() if value is not None},
            )
        )

    def _error(
        self,
        issues: list[ProductionReadinessIssue],
        code: str,
        message: str,
        recommendation: str,
        **context: Any,
    ) -> None:
        self._add(issues, "error", code, message, recommendation, **context)

    def _warning(
        self,
        issues: list[ProductionReadinessIssue],
        code: str,
        message: str,
        recommendation: str,
        **context: Any,
    ) -> None:
        self._add(issues, "warning", code, message, recommendation, **context)

    def _path_exists(self, value: Any) -> bool:
        return isinstance(value, str) and bool(value) and Path(value).exists()
