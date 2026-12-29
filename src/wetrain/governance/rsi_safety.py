"""Safety gates for recursive self-improvement feedback loops."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from ..memory.outcome import MutationOutcome


@dataclass(slots=True)
class SafetyDecision:
    """Result of checking whether RSI may continue applying mutations."""

    allowed: bool
    reason: str
    checks: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {"allowed": self.allowed, "reason": self.reason, "checks": dict(self.checks)}


@dataclass(slots=True)
class RSISafetyGuard:
    """Detect runaway, overly concentrated, or stale self-improvement loops.

    The guard is passive until attached to a runtime.  It never changes an
    agent's parameters; it only returns a decision that the orchestrator uses
    to stop applying new mutations.  Existing rollback behavior remains the
    final protection for already-applied changes.
    """

    max_consecutive_improvements: int = 20
    max_improvement_rate: float = 0.5
    min_diversity: float = 0.1
    diversity_window: int = 10
    stagnation_window: int = 0
    min_reward: float = 0.0
    _blocked: SafetyDecision | None = None

    def __post_init__(self) -> None:
        if self.max_consecutive_improvements <= 0:
            raise ValueError("max_consecutive_improvements must be positive.")
        if self.max_improvement_rate < 0:
            raise ValueError("max_improvement_rate must be non-negative.")
        if not 0.0 <= self.min_diversity <= 1.0:
            raise ValueError("min_diversity must be in [0, 1].")
        if self.diversity_window <= 0:
            raise ValueError("diversity_window must be positive.")
        if self.stagnation_window < 0:
            raise ValueError("stagnation_window must be non-negative.")

    @property
    def blocked(self) -> bool:
        return self._blocked is not None

    @property
    def decision(self) -> SafetyDecision | None:
        return self._blocked

    def reset(self) -> None:
        """Clear a safety stop after an operator explicitly re-arms the loop."""

        self._blocked = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration and current latch state."""

        return {
            "max_consecutive_improvements": self.max_consecutive_improvements,
            "max_improvement_rate": self.max_improvement_rate,
            "min_diversity": self.min_diversity,
            "diversity_window": self.diversity_window,
            "stagnation_window": self.stagnation_window,
            "min_reward": self.min_reward,
            "blocked": self.blocked,
            "decision": self.decision.to_dict() if self.decision is not None else None,
        }

    def check(self, outcomes: Sequence[MutationOutcome]) -> SafetyDecision:
        """Evaluate recent outcomes and latch the first unsafe condition."""

        if self._blocked is not None:
            return self._blocked
        recent = list(outcomes)
        checks: dict[str, Any] = {
            "outcome_count": len(recent),
            "consecutive_improvements": self._consecutive_improvements(recent),
            "latest_improvement_rate": self._latest_improvement_rate(recent),
            "diversity": self._diversity(recent),
        }

        if checks["consecutive_improvements"] > self.max_consecutive_improvements:
            return self._latch(
                "maximum consecutive improvements exceeded; RSI loop paused",
                checks,
            )
        if checks["latest_improvement_rate"] > self.max_improvement_rate:
            return self._latch(
                "single mutation improvement rate exceeded safety limit; RSI loop paused",
                checks,
            )
        if len(recent) >= self.diversity_window and checks["diversity"] < self.min_diversity:
            return self._latch(
                "mutation diversity fell below safety limit; RSI loop paused",
                checks,
            )
        if self.stagnation_window > 0 and len(recent) >= self.stagnation_window:
            tail = recent[-self.stagnation_window :]
            if tail and all(outcome.reward <= self.min_reward for outcome in tail):
                return self._latch(
                    "recent mutation rewards stagnated; RSI loop paused",
                    checks,
                )
        return SafetyDecision(allowed=True, reason="RSI safety checks passed", checks=checks)

    def _latch(self, reason: str, checks: dict[str, Any]) -> SafetyDecision:
        self._blocked = SafetyDecision(allowed=False, reason=reason, checks=checks)
        return self._blocked

    @staticmethod
    def _consecutive_improvements(outcomes: Sequence[MutationOutcome]) -> int:
        count = 0
        for outcome in reversed(outcomes):
            if outcome.category != "improved":
                break
            count += 1
        return count

    @staticmethod
    def _latest_improvement_rate(outcomes: Sequence[MutationOutcome]) -> float:
        if not outcomes:
            return 0.0
        outcome = outcomes[-1]
        baseline = max(abs(outcome.metric_before), 1e-12)
        return abs(outcome.metric_after - outcome.metric_before) / baseline

    def _diversity(self, outcomes: Sequence[MutationOutcome]) -> float:
        if not outcomes:
            return 1.0
        window = list(outcomes[-self.diversity_window :])
        signatures = {(outcome.agent_name, outcome.action) for outcome in window}
        return len(signatures) / len(window)
