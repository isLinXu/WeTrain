"""Quantitative feedback for agent mutations.

Rollback guards answer whether a mutation must be reverted.  This module adds
the complementary question needed for self-improving agents: how much did the
mutation change the trajectory, and is that signal trustworthy?
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ..core.state import TrainingState
    from ..governance.rollback import PendingRollback


@dataclass(slots=True)
class MutationOutcome:
    """Attribution result for one completed mutation observation window.

    ``causal_effect`` is direction-normalized: positive values move the goal
    in the desired direction for both minimization and maximization metrics.
    This makes outcomes directly usable as policy-learning rewards.
    """

    action: str
    agent_name: str
    applied_step: int
    evaluated_step: int
    metric_before: float
    metric_after: float
    trend_before: float
    trend_after: float
    causal_effect: float
    confidence: float
    category: str
    metric: str = "loss"
    lower_bound: float = 0.0
    upper_bound: float = 0.0
    sample_size_before: int = 0
    sample_size_after: int = 0
    rolled_back: bool = False
    context: dict[str, float] | None = None
    similarity: float | None = None
    timeline_id: str | None = None

    @property
    def outcome_id(self) -> str:
        """Stable event id used to de-duplicate snapshots within one experiment."""

        return f"{self.agent_name}:{self.action}:{self.applied_step}:{self.evaluated_step}"

    @property
    def reward(self) -> float:
        """Confidence-weighted reward for policy adapters."""

        return self.causal_effect * self.confidence

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["outcome_id"] = self.outcome_id
        payload["reward"] = self.reward
        return payload

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "MutationOutcome":
        fields = {
            "action",
            "agent_name",
            "applied_step",
            "evaluated_step",
            "metric_before",
            "metric_after",
            "trend_before",
            "trend_after",
            "causal_effect",
            "confidence",
            "category",
            "metric",
            "lower_bound",
            "upper_bound",
            "sample_size_before",
            "sample_size_after",
            "rolled_back",
            "context",
            "similarity",
            "timeline_id",
        }
        return cls(**{key: value for key, value in payload.items() if key in fields})


@dataclass(slots=True)
class OutcomeEvaluator:
    """Estimate a mutation's trajectory effect from before/after observations.

    The estimator is deliberately lightweight and deterministic.  It compares
    least-squares metric slopes before and after an intervention, then scales
    confidence by the residual variance and the number of observed points.
    This is a difference-in-differences approximation suitable for the short
    online observation windows used by the runtime; it does not claim a full
    causal identification in the statistical-experiment sense.
    """

    trend_window: int = 5
    min_confidence: float = 0.55
    noise_tolerance: float = 1e-8

    def __post_init__(self) -> None:
        if self.trend_window < 2:
            raise ValueError("OutcomeEvaluator.trend_window must be at least 2.")
        if not 0.0 <= self.min_confidence <= 1.0:
            raise ValueError("OutcomeEvaluator.min_confidence must be in [0, 1].")
        if self.noise_tolerance < 0:
            raise ValueError("OutcomeEvaluator.noise_tolerance must be non-negative.")

    def evaluate(
        self,
        pending: "PendingRollback",
        current: float,
        state: "TrainingState",
        *,
        direction: str,
    ) -> MutationOutcome:
        """Score a completed observation window for ``pending``."""

        if direction not in {"min", "max"}:
            raise ValueError("Outcome evaluation direction must be 'min' or 'max'.")

        before_points = self._points(pending.snapshot.state, pending.metric)
        before_points = [point for point in before_points if point[0] <= pending.applied_step][-self.trend_window :]

        after_points = self._points(state, pending.metric)
        after_points = [point for point in after_points if point[0] >= pending.applied_step][-self.trend_window :]
        after_points = self._with_fallback_points(
            after_points,
            baseline=pending.baseline,
            applied_step=pending.applied_step,
            current=float(current),
            evaluated_step=state.step,
        )

        trend_before, variance_before = self._trend_and_variance(before_points)
        trend_after, variance_after = self._trend_and_variance(after_points)
        raw_effect = trend_after - trend_before
        causal_effect = -raw_effect if direction == "min" else raw_effect

        standard_error = math.sqrt(
            variance_before / max(len(before_points), 1) + variance_after / max(len(after_points), 1)
        )
        # The applied-step baseline belongs to both local slope windows, but is
        # still one observation. Do not count that shared boundary twice when
        # scaling the evidence strength.
        sample_steps = {step for step, _ in before_points}
        sample_steps.update(step for step, _ in after_points)
        confidence = self._confidence(causal_effect, standard_error, len(sample_steps))
        lower_bound = causal_effect - 1.96 * standard_error
        upper_bound = causal_effect + 1.96 * standard_error
        category = self._category(causal_effect, confidence)

        return MutationOutcome(
            action=pending.action,
            agent_name=pending.agent_name,
            applied_step=pending.applied_step,
            evaluated_step=state.step,
            metric_before=pending.baseline,
            metric_after=float(current),
            trend_before=trend_before,
            trend_after=trend_after,
            causal_effect=causal_effect,
            confidence=confidence,
            category=category,
            metric=pending.metric,
            timeline_id=state.timeline_id,
            lower_bound=lower_bound,
            upper_bound=upper_bound,
            sample_size_before=len(before_points),
            sample_size_after=len(after_points),
            context=self._context(pending, state),
        )

    def _points(self, state: "TrainingState", metric: str) -> list[tuple[int, float]]:
        series = state.metric_history(metric) or []
        return [(int(step), float(value)) for step, value in series]

    def _with_fallback_points(
        self,
        points: list[tuple[int, float]],
        *,
        baseline: float,
        applied_step: int,
        current: float,
        evaluated_step: int,
    ) -> list[tuple[int, float]]:
        by_step = {step: value for step, value in points}
        by_step.setdefault(applied_step, float(baseline))
        by_step[evaluated_step] = float(current)
        return sorted(by_step.items())[-self.trend_window :]

    @staticmethod
    def _trend_and_variance(points: list[tuple[int, float]]) -> tuple[float, float]:
        if len(points) < 2:
            return 0.0, 0.0
        xs = [float(step) for step, _ in points]
        ys = [value for _, value in points]
        mean_x = sum(xs) / len(xs)
        mean_y = sum(ys) / len(ys)
        denominator = sum((value - mean_x) ** 2 for value in xs)
        if denominator == 0:
            return 0.0, 0.0
        slope = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys, strict=True)) / denominator
        if len(points) < 3:
            return slope, 0.0
        residuals = [y - (mean_y + slope * (x - mean_x)) for x, y in zip(xs, ys, strict=True)]
        return slope, sum(value * value for value in residuals) / max(len(points) - 2, 1)

    @staticmethod
    def _confidence(effect: float, standard_error: float, sample_size: int) -> float:
        if abs(effect) <= 1e-15:
            return 0.0
        if standard_error <= 1e-15:
            signal_confidence = 1.0
        else:
            signal_confidence = 1.0 - math.exp(-abs(effect) / standard_error)
        evidence = min(1.0, sample_size / 4.0)
        return max(0.0, min(1.0, signal_confidence * evidence))

    def _category(self, effect: float, confidence: float) -> str:
        if abs(effect) <= self.noise_tolerance:
            return "neutral"
        if confidence < self.min_confidence:
            return "noise"
        return "improved" if effect > 0 else "harmful"

    @staticmethod
    def _context(pending: "PendingRollback", state: "TrainingState") -> dict[str, float]:
        before_state = pending.snapshot.state
        metric_trend = float(before_state.query(pending.metric, aggregation="trend", window=5) or 0.0)
        metric_mean = float(before_state.query(pending.metric, aggregation="mean", window=5) or pending.baseline)
        metric_std = float(before_state.query(pending.metric, aggregation="std", window=5) or 0.0)
        scale = max(abs(metric_mean), abs(pending.baseline), 1e-8)
        metric_cv = min(10.0, metric_std / scale)
        normalized_slope = max(-10.0, min(10.0, metric_trend / scale))

        max_steps_raw = before_state.runtime.get("max_steps") or state.runtime.get("max_steps")
        if not isinstance(max_steps_raw, (int, float)) or max_steps_raw <= 0:
            exp_node = pending.snapshot.graph.nodes.get("experiment")
            if exp_node is not None:
                goal_cfg = exp_node.config.get("goal", {})
                if isinstance(goal_cfg, dict):
                    max_steps_raw = goal_cfg.get("max_steps")
        horizon = float(max_steps_raw) if isinstance(max_steps_raw, (int, float)) and max_steps_raw > 0 else 1000.0
        progress = min(1.0, max(0.0, float(pending.applied_step) / horizon))
        evaluated_progress = min(1.0, max(0.0, float(state.step) / horizon))

        grad_norm = before_state.metric("gradient_norm")
        grad_mean = before_state.query("gradient_norm", aggregation="mean", window=5)
        if isinstance(grad_norm, (int, float)) and isinstance(grad_mean, (int, float)) and abs(grad_mean) > 1e-8:
            grad_health_ratio = min(10.0, float(grad_norm) / abs(float(grad_mean)))
        else:
            grad_health_ratio = 1.0

        return {
            "progress": progress,
            "learning_rate": float(before_state.learning_rate or 0.0),
            "metric": float(pending.baseline),
            "metric_trend": metric_trend,
            "metric_mean": metric_mean,
            "graph_node_count": float(len(pending.snapshot.graph.nodes)),
            "evaluated_progress": evaluated_progress,
            "metric_cv": metric_cv,
            "normalized_slope": normalized_slope,
            "grad_health_ratio": grad_health_ratio,
        }
