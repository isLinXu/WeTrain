from __future__ import annotations

import copy
from dataclasses import dataclass, field
from math import isfinite
from typing import Any

from ..core.graph import Graph
from ..core.state import TrainingState


@dataclass(slots=True)
class RollbackPolicy:
    """Evaluate agent interventions after a short observation window.

    ``window_steps`` is a safety-critical parameter: the default review is a
    one-shot check at the deadline. If the metric still looks fine then and
    the watch is cleared, a *delayed* divergence later has no protection.

    Safer defaults for the Experiment builder enable a post-window
    ``magnitude_guard_factor`` so order-of-magnitude collapses after the
    window still trigger a restore. Pass ``magnitude_guard_factor=None`` to
    keep the legacy clear-on-pass behaviour.
    """

    enabled: bool = True
    actions: set[str] = field(default_factory=lambda: {"adjust_learning_rate"})
    monitor_metric: str | None = None
    window_steps: int = 3
    max_regression: float = 0.0
    # Keep reviewing with the same failed() rule after the window passes.
    persist_watch: bool = False
    # After the window passes without failure, keep a lighter watch that
    # triggers only on order-of-magnitude deterioration. None disables.
    magnitude_guard_factor: float | None = None

    def validate(self) -> None:
        """Validate the mutable policy before it crosses a serialized boundary."""
        if type(self.enabled) is not bool or type(self.persist_watch) is not bool:
            raise ValueError("RollbackPolicy enabled and persist_watch must be booleans")
        if not isinstance(self.actions, set) or any(
            not isinstance(action, str) or not action.strip() for action in self.actions
        ):
            raise ValueError("RollbackPolicy.actions must be a set of non-empty strings")
        if self.monitor_metric is not None and (
            not isinstance(self.monitor_metric, str) or not self.monitor_metric.strip()
        ):
            raise ValueError("RollbackPolicy.monitor_metric must be a non-empty string or None")
        if type(self.window_steps) is not int or self.window_steps < 0:
            raise ValueError("RollbackPolicy.window_steps must be a non-negative integer")
        if (
            isinstance(self.max_regression, bool)
            or not isinstance(self.max_regression, (int, float))
            or not isfinite(float(self.max_regression))
        ):
            raise ValueError("RollbackPolicy.max_regression must be a finite number")
        if self.magnitude_guard_factor is not None and (
            isinstance(self.magnitude_guard_factor, bool)
            or not isinstance(self.magnitude_guard_factor, (int, float))
            or not isfinite(float(self.magnitude_guard_factor))
        ):
            raise ValueError("RollbackPolicy.magnitude_guard_factor must be finite or None")

    def should_track(self, decision: Any) -> bool:
        from .policy import canonical_action

        return self.enabled and canonical_action(decision.action) in {canonical_action(action) for action in self.actions} and self.window_steps > 0

    def metric_name(self, primary_metric: str) -> str:
        return self.monitor_metric or primary_metric

    def failed(self, *, baseline: float, current: float, direction: str) -> bool:
        if not isfinite(current) or not isfinite(baseline):
            return True
        if direction == "min":
            return current > baseline + self.max_regression
        return current < baseline - self.max_regression

    def magnitude_failed(
        self,
        *,
        baseline: float,
        current: float,
        direction: str,
        factor: float,
    ) -> bool:
        """True when ``current`` is an order-of-magnitude worse than ``baseline``."""
        if not isfinite(current) or not isfinite(baseline):
            return True
        if factor <= 1.0:
            return self.failed(baseline=baseline, current=current, direction=direction)
        abs_baseline = abs(baseline)
        if abs_baseline < 1e-12:
            # Near-zero baseline: use a small absolute floor so we still catch blow-ups.
            threshold = factor * 1e-6
            if direction == "min":
                return current > threshold
            return current < -threshold
        if direction == "min":
            return current > abs_baseline * factor
        return current < abs_baseline / factor

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "enabled": self.enabled,
            "actions": sorted(self.actions),
            "monitor_metric": self.monitor_metric,
            "window_steps": self.window_steps,
            "max_regression": self.max_regression,
            "persist_watch": self.persist_watch,
            "magnitude_guard_factor": self.magnitude_guard_factor,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | "RollbackPolicy") -> "RollbackPolicy":
        if isinstance(payload, RollbackPolicy):
            payload.validate()
            return copy.deepcopy(payload)
        if not isinstance(payload, dict):
            raise TypeError("RollbackPolicy payload must be an object")
        allowed = {
            "enabled", "actions", "monitor_metric", "window_steps", "max_regression",
            "persist_watch", "magnitude_guard_factor",
        }
        extra = set(payload) - allowed
        if extra:
            raise ValueError(f"RollbackPolicy payload has unsupported fields: {sorted(extra)}")
        raw_actions = payload.get("actions", ["adjust_learning_rate"])
        if not isinstance(raw_actions, (list, tuple, set)):
            raise TypeError("RollbackPolicy.actions payload must be a sequence of action names")
        policy = cls(
            enabled=payload.get("enabled", True),
            actions=set(raw_actions),
            monitor_metric=payload.get("monitor_metric"),
            window_steps=payload.get("window_steps", 3),
            max_regression=payload.get("max_regression", 0.0),
            persist_watch=payload.get("persist_watch", False),
            magnitude_guard_factor=payload.get("magnitude_guard_factor"),
        )
        policy.validate()
        return policy


@dataclass(slots=True)
class RollbackSnapshot:
    graph: Graph
    state: TrainingState
    learning_rate: float | None


@dataclass(slots=True)
class PendingRollback:
    agent_name: str
    action: str
    reason: str
    payload: dict[str, Any]
    applied_step: int
    deadline_step: int
    metric: str
    baseline: float
    snapshot: RollbackSnapshot
    agent: Any | None = field(default=None, repr=False, compare=False)
    # "window" (initial), "magnitude" (post-window blow-up guard), "persist" (same rule forever)
    watch_mode: str = "window"
    magnitude_factor: float | None = None
    timeline_id: str | None = None


def snapshot_for_rollback(graph: Graph, state: TrainingState) -> RollbackSnapshot:
    return RollbackSnapshot(
        graph=clone_graph(graph),
        state=copy.deepcopy(state),
        learning_rate=state.learning_rate,
    )


def clone_graph(graph: Graph) -> Graph:
    return graph.clone()
