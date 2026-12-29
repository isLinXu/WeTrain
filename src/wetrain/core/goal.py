from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from numbers import Real
from operator import index
from typing import Any


def _finite_metric_value(value: Any) -> float | None:
    """Normalize real numeric observations without treating booleans as metrics."""
    if isinstance(value, bool) or not isinstance(value, Real):
        return None
    try:
        normalized = float(value)
    except (OverflowError, TypeError, ValueError):
        return None
    return normalized if isfinite(normalized) else None


def _step_count(name: str, value: Any, *, minimum: int) -> int:
    if isinstance(value, bool):
        raise ValueError(f"Goal.{name} must be an integer >= {minimum}")
    try:
        normalized = index(value)
    except TypeError as exc:
        raise ValueError(f"Goal.{name} must be an integer >= {minimum}") from exc
    if normalized < minimum:
        raise ValueError(f"Goal.{name} must be an integer >= {minimum}")
    return normalized


@dataclass(slots=True)
class Goal:
    """Optimization goal for an experiment."""

    primary_metric: str = "loss"
    direction: str = "min"
    target: float | None = None
    max_steps: int = 100
    steps_per_epoch: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.primary_metric, str) or not self.primary_metric.strip():
            raise ValueError("Goal.primary_metric must be a non-empty string")
        self.primary_metric = self.primary_metric.strip()
        if not isinstance(self.direction, str) or self.direction not in {"min", "max"}:
            raise ValueError("Goal.direction must be 'min' or 'max'")
        if self.target is not None:
            target = _finite_metric_value(self.target)
            if target is None:
                raise ValueError("Goal.target must be a finite real number or None")
            self.target = target
        self.max_steps = _step_count("max_steps", self.max_steps, minimum=1)
        self.steps_per_epoch = _step_count("steps_per_epoch", self.steps_per_epoch, minimum=0)

    def epoch_for_step(self, step: int) -> int | None:
        """Return the epoch index a step belongs to, or ``None`` when epochs are disabled.

        Epochs are opt-in: when ``steps_per_epoch`` is ``0`` (the default) the
        runtime stays purely step-based and no epoch boundaries are reported.
        """

        if self.steps_per_epoch <= 0:
            return None
        return (step - 1) // self.steps_per_epoch + 1

    def is_epoch_boundary(self, step: int) -> bool:
        """True when ``step`` closes an epoch (only when epochs are enabled)."""

        if self.steps_per_epoch <= 0:
            return False
        return step % self.steps_per_epoch == 0

    def reached(self, metric_value: float) -> bool:
        if self.target is None:
            return False
        normalized_metric = _finite_metric_value(metric_value)
        target = _finite_metric_value(self.target)
        if normalized_metric is None or target is None:
            return False
        if self.direction == "min":
            return normalized_metric <= target
        if self.direction == "max":
            return normalized_metric >= target
        raise ValueError(f"Unsupported goal direction: {self.direction}")

    def progress(self, metric_value: float | None, best_metric: float | None) -> float | None:
        if self.target is None or best_metric is None:
            return None
        normalized_metric = _finite_metric_value(metric_value)
        normalized_best = _finite_metric_value(best_metric)
        target = _finite_metric_value(self.target)
        if normalized_metric is None or normalized_best is None or target is None:
            return None
        if self.direction == "min":
            if normalized_metric <= target:
                return 1.0
            baseline = max(normalized_best, normalized_metric)
            scale = max(abs(baseline), abs(normalized_metric), abs(target), 1.0)
            denominator = baseline / scale - target / scale
            if denominator <= 0:
                return None
            progress = (baseline / scale - normalized_metric / scale) / denominator
        elif self.direction == "max":
            if normalized_metric >= target:
                return 1.0
            baseline = normalized_best
            if baseline >= target:
                return 0.0
            scale = max(abs(baseline), abs(normalized_metric), abs(target), 1.0)
            denominator = target / scale - baseline / scale
            if denominator <= 0:
                return None
            progress = (normalized_metric / scale - baseline / scale) / denominator
        else:
            raise ValueError(f"Unsupported goal direction: {self.direction}")
        if not isfinite(progress):
            return None
        return max(0.0, min(1.0, progress))
