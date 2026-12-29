"""Multi-objective optimization for WeTrain.

Provides:
- ObjectiveSpec: describes a single optimization objective.
- MultiObjectiveOptimizer: computes Pareto-optimal solutions from multiple objectives.
- ScalarizationStrategy: different methods for scalarizing multi-objective problems.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class ObjectiveSpec:
    """Describes a single optimization objective.

    Attributes:
        name: Human-readable name (e.g., "accuracy", "latency").
        metric_key: Key in the training state metrics dict.
        direction: "min" or "max" — whether lower or higher is better.
        weight: Relative weight for scalarization (default 1.0).
        threshold: Optional threshold — objectives below/above this are considered satisfied.
    """

    name: str
    metric_key: str
    direction: str = "max"  # "min" or "max"
    weight: float = 1.0
    threshold: float | None = None

    def evaluate(self, metrics: dict[str, float]) -> float | None:
        """Evaluate this objective from a metrics dict. Returns None if key missing."""
        value = metrics.get(self.metric_key)
        if value is None:
            return None
        return float(value)

    def is_satisfied(self, metrics: dict[str, float]) -> bool | None:
        """Check if the objective meets its threshold. Returns None if no threshold or key missing."""
        if self.threshold is None:
            return None
        value = self.evaluate(metrics)
        if value is None:
            return None
        if self.direction == "min":
            return value <= self.threshold
        return value >= self.threshold


class ScalarizationStrategy:
    """Methods for scalarizing multi-objective problems into a single value."""

    @staticmethod
    def weighted_sum(
        objectives: list[ObjectiveSpec],
        metrics: dict[str, float],
    ) -> float | None:
        """Compute weighted sum of normalized objectives.

        All objectives are normalized to the same direction (maximize).
        Returns None if any objective value is missing.
        """
        total = 0.0
        total_weight = 0.0
        for obj in objectives:
            value = obj.evaluate(metrics)
            if value is None:
                return None
            # Normalize direction: for "min", negate
            normalized = value if obj.direction == "max" else -value
            total += obj.weight * normalized
            total_weight += obj.weight
        return total / total_weight if total_weight > 0 else None

    @staticmethod
    def chebyshev(
        objectives: list[ObjectiveSpec],
        metrics: dict[str, float],
        reference_point: dict[str, float] | None = None,
    ) -> float | None:
        """Compute Chebyshev scalarization (min-max weighted distance).

        Uses the maximum weighted deviation from a reference point.
        If no reference point is given, uses 0 for "max" and 1 for "min".
        """
        max_deviation = float("-inf")
        for obj in objectives:
            value = obj.evaluate(metrics)
            if value is None:
                return None
            ref = reference_point.get(obj.metric_key, 0.0) if reference_point else 0.0
            if obj.direction == "max":
                deviation = obj.weight * (ref - value)
            else:
                deviation = obj.weight * (value - ref)
            max_deviation = max(max_deviation, deviation)
        return max_deviation if max_deviation != float("-inf") else None


@dataclass
class MultiObjectiveResult:
    """Result of multi-objective evaluation."""

    scalar_value: float | None
    objective_values: dict[str, float | None]
    satisfied: dict[str, bool | None]
    all_satisfied: bool | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "scalar_value": self.scalar_value,
            "objective_values": self.objective_values,
            "satisfied": self.satisfied,
            "all_satisfied": self.all_satisfied,
        }


class MultiObjectiveOptimizer:
    """Computes multi-objective optimization evaluations.

    Supports:
    - Weighted sum scalarization
    - Chebyshev scalarization
    - Pareto dominance checks
    - Constraint satisfaction (thresholds)

    Usage::

        optimizer = MultiObjectiveOptimizer([
            ObjectiveSpec("accuracy", "val_accuracy", direction="max", weight=1.0),
            ObjectiveSpec("latency", "inference_time", direction="min", weight=0.5),
        ])
        result = optimizer.evaluate(metrics)
        if result.all_satisfied:
            print("All objectives met!")
    """

    def __init__(
        self,
        objectives: list[ObjectiveSpec],
        scalarization: str = "weighted_sum",
        reference_point: dict[str, float] | None = None,
    ) -> None:
        self.objectives = objectives
        self.scalarization = scalarization
        self.reference_point = reference_point

    def evaluate(self, metrics: dict[str, float]) -> MultiObjectiveResult:
        """Evaluate all objectives against the given metrics."""
        objective_values: dict[str, float | None] = {}
        satisfied: dict[str, bool | None] = {}

        for obj in self.objectives:
            objective_values[obj.name] = obj.evaluate(metrics)
            satisfied[obj.name] = obj.is_satisfied(metrics)

        # Compute scalar value
        if self.scalarization == "weighted_sum":
            scalar = ScalarizationStrategy.weighted_sum(self.objectives, metrics)
        elif self.scalarization == "chebyshev":
            scalar = ScalarizationStrategy.chebyshev(self.objectives, metrics, self.reference_point)
        else:
            raise ValueError(f"Unknown scalarization: {self.scalarization}")

        # Check if all objectives with thresholds are satisfied
        thresholded = {k: v for k, v in satisfied.items() if v is not None}
        all_satisfied = all(thresholded.values()) if thresholded else None

        return MultiObjectiveResult(
            scalar_value=scalar,
            objective_values=objective_values,
            satisfied=satisfied,
            all_satisfied=all_satisfied,
        )

    def dominates(
        self,
        metrics_a: dict[str, float],
        metrics_b: dict[str, float],
    ) -> bool | None:
        """Check if metrics_a Pareto-dominates metrics_b.

        Returns True if a is at least as good as b in all objectives
        and strictly better in at least one. Returns None if any value is missing.
        """
        at_least_one_strictly_better = False
        for obj in self.objectives:
            val_a = obj.evaluate(metrics_a)
            val_b = obj.evaluate(metrics_b)
            if val_a is None or val_b is None:
                return None
            if obj.direction == "max":
                if val_a < val_b:
                    return False
                if val_a > val_b:
                    at_least_one_strictly_better = True
            else:  # "min"
                if val_a > val_b:
                    return False
                if val_a < val_b:
                    at_least_one_strictly_better = True
        return at_least_one_strictly_better

    def pareto_front(
        self,
        metrics_list: list[dict[str, float]],
    ) -> list[int]:
        """Return indices of metrics that are on the Pareto front.

        A point is on the Pareto front if no other point dominates it.
        """
        dominated: set[int] = set()
        for i in range(len(metrics_list)):
            if i in dominated:
                continue
            for j in range(len(metrics_list)):
                if i == j or j in dominated:
                    continue
                if self.dominates(metrics_list[j], metrics_list[i]) is True:
                    dominated.add(i)
                    break
        return [i for i in range(len(metrics_list)) if i not in dominated]
