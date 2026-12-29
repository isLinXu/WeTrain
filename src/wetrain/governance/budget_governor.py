"""Compute, Token, and Zero-Progress Budget Governor for RL & LLM Training.

``InterventionPolicy`` governs *how often* agents may change hyperparameters.
``ComputeBudgetGovernor`` governs *how much real compute* a run may spend:
- Total wall-clock GPU-hours (``max_gpu_hours``)
- Total generated + prompt tokens (``max_total_tokens``)
- Total rollouts (``max_total_rollouts``)
- Consecutive zero-effective-sample burn steps (``max_consecutive_zero_effective_steps``)

When consumption crosses ``soft_ratio`` (default 0.75), the governor returns a
``throttle`` recommendation (e.g. shrink ``group_size`` and ``max_tokens``) so
controllers like :class:`RLVRCurriculumController` can stretch remaining budget.
When consumption crosses 1.0 (hard cap) or hits the zero-progress burn limit, it
emits ``halt`` with ``should_stop=True`` and ``require_final_anchor=True``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from time import monotonic
from typing import Any


@dataclass(slots=True)
class ComputeBudgetPolicy:
    """Soft and hard resource ceilings for one training run."""

    max_gpu_hours: float | None = None
    max_total_tokens: int | None = None
    max_total_rollouts: int | None = None
    soft_ratio: float = 0.75
    throttle_group_size_scale: float = 0.5
    throttle_max_tokens_scale: float = 0.75
    max_consecutive_zero_effective_steps: int | None = None
    num_gpus: int = 1

    def __post_init__(self) -> None:
        if self.max_gpu_hours is not None and self.max_gpu_hours <= 0.0:
            raise ValueError("max_gpu_hours must be > 0 or None")
        if self.max_total_tokens is not None and self.max_total_tokens <= 0:
            raise ValueError("max_total_tokens must be > 0 or None")
        if self.max_total_rollouts is not None and self.max_total_rollouts <= 0:
            raise ValueError("max_total_rollouts must be > 0 or None")
        if not (0.0 < self.soft_ratio < 1.0):
            raise ValueError("soft_ratio must be strictly between 0 and 1")
        if not (0.0 < self.throttle_group_size_scale <= 1.0):
            raise ValueError("throttle_group_size_scale must be in (0, 1]")
        if not (0.0 < self.throttle_max_tokens_scale <= 1.0):
            raise ValueError("throttle_max_tokens_scale must be in (0, 1]")
        if self.max_consecutive_zero_effective_steps is not None and self.max_consecutive_zero_effective_steps <= 0:
            raise ValueError("max_consecutive_zero_effective_steps must be > 0 or None")
        if self.num_gpus <= 0:
            raise ValueError("num_gpus must be > 0")


@dataclass(slots=True)
class BudgetDecision:
    """Action returned after accounting for one training step."""

    step: int
    level: str  # "ok" | "throttle" | "halt"
    should_stop: bool
    require_final_anchor: bool
    recommended_group_size_scale: float
    recommended_max_tokens_scale: float
    utilization: float
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "level": self.level,
            "should_stop": self.should_stop,
            "require_final_anchor": self.require_final_anchor,
            "recommended_group_size_scale": self.recommended_group_size_scale,
            "recommended_max_tokens_scale": self.recommended_max_tokens_scale,
            "utilization": round(self.utilization, 6),
            "reasons": list(self.reasons),
        }


class ComputeBudgetGovernor:
    """Tracks GPU-hours, token burn, rollout spend, and effective gradient efficiency."""

    def __init__(self, policy: ComputeBudgetPolicy | None = None) -> None:
        self.policy = policy or ComputeBudgetPolicy()
        self._start_time = monotonic()
        self._total_tokens: int = 0
        self._total_rollouts: int = 0
        self._total_effective_samples: int = 0
        self._total_gpu_hours: float = 0.0
        self._steps_observed: int = 0
        self._consecutive_zero_effective_steps: int = 0
        self._last_decision: BudgetDecision | None = None

    @property
    def total_tokens(self) -> int:
        return self._total_tokens

    @property
    def total_rollouts(self) -> int:
        return self._total_rollouts

    @property
    def total_gpu_hours(self) -> float:
        return self._total_gpu_hours

    @property
    def tokens_per_effective_sample(self) -> float | None:
        if self._total_effective_samples <= 0:
            return None
        return self._total_tokens / self._total_effective_samples

    def record_step(
        self,
        *,
        step: int,
        tokens: int = 0,
        rollouts: int = 0,
        effective_samples: int | None = None,
        step_duration_seconds: float | None = None,
    ) -> BudgetDecision:
        """Account for one step's compute spend and evaluate soft/hard budget ceilings."""
        if tokens < 0 or rollouts < 0:
            raise ValueError("tokens and rollouts must be non-negative")
        self._steps_observed += 1
        self._total_tokens += int(tokens)
        self._total_rollouts += int(rollouts)

        if step_duration_seconds is not None:
            if step_duration_seconds < 0.0:
                raise ValueError("step_duration_seconds must be >= 0")
            self._total_gpu_hours += (float(step_duration_seconds) * self.policy.num_gpus) / 3600.0
        else:
            elapsed = max(0.0, monotonic() - self._start_time)
            self._total_gpu_hours = (elapsed * self.policy.num_gpus) / 3600.0

        if effective_samples is not None:
            eff = int(effective_samples)
            if eff < 0:
                raise ValueError("effective_samples must be >= 0")
            self._total_effective_samples += eff
            if eff == 0:
                self._consecutive_zero_effective_steps += 1
            else:
                self._consecutive_zero_effective_steps = 0

        ratios: dict[str, float] = {}
        if self.policy.max_gpu_hours is not None:
            ratios["gpu_hours"] = self._total_gpu_hours / self.policy.max_gpu_hours
        if self.policy.max_total_tokens is not None:
            ratios["tokens"] = self._total_tokens / self.policy.max_total_tokens
        if self.policy.max_total_rollouts is not None:
            ratios["rollouts"] = self._total_rollouts / self.policy.max_total_rollouts

        max_util = max(ratios.values(), default=0.0)
        hard_reasons: list[str] = []
        soft_reasons: list[str] = []

        for dim, ratio in ratios.items():
            if ratio >= 1.0:
                hard_reasons.append(f"{dim}_hard_budget_exceeded({ratio:.2%})")
            elif ratio >= self.policy.soft_ratio:
                soft_reasons.append(f"{dim}_soft_budget_reached({ratio:.2%})")

        if (
            self.policy.max_consecutive_zero_effective_steps is not None
            and self._consecutive_zero_effective_steps >= self.policy.max_consecutive_zero_effective_steps
        ):
            hard_reasons.append(
                f"zero_effective_progress_burn({self._consecutive_zero_effective_steps}_steps)"
            )

        if hard_reasons:
            decision = BudgetDecision(
                step=int(step),
                level="halt",
                should_stop=True,
                require_final_anchor=True,
                recommended_group_size_scale=0.0,
                recommended_max_tokens_scale=0.0,
                utilization=max_util,
                reasons=hard_reasons,
            )
        elif soft_reasons:
            decision = BudgetDecision(
                step=int(step),
                level="throttle",
                should_stop=False,
                require_final_anchor=False,
                recommended_group_size_scale=self.policy.throttle_group_size_scale,
                recommended_max_tokens_scale=self.policy.throttle_max_tokens_scale,
                utilization=max_util,
                reasons=soft_reasons,
            )
        else:
            decision = BudgetDecision(
                step=int(step),
                level="ok",
                should_stop=False,
                require_final_anchor=False,
                recommended_group_size_scale=1.0,
                recommended_max_tokens_scale=1.0,
                utilization=max_util,
                reasons=[],
            )

        self._last_decision = decision
        return decision

    def summary(self) -> dict[str, Any]:
        return {
            "steps_observed": self._steps_observed,
            "total_tokens": self._total_tokens,
            "total_rollouts": self._total_rollouts,
            "total_effective_samples": self._total_effective_samples,
            "tokens_per_effective_sample": self.tokens_per_effective_sample,
            "total_gpu_hours": round(self._total_gpu_hours, 6),
            "consecutive_zero_effective_steps": self._consecutive_zero_effective_steps,
            "last_decision": self._last_decision.to_dict() if self._last_decision else None,
        }


__all__ = [
    "BudgetDecision",
    "ComputeBudgetGovernor",
    "ComputeBudgetPolicy",
]
