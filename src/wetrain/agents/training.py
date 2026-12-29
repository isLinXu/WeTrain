"""Core training agents: adaptive LR, recovery, reporting, memory."""

from __future__ import annotations

from math import isfinite
from typing import Any

from ..core.goal import Goal, _finite_metric_value
from ..core.graph import Graph
from ..core.protocols import MutationProvider
from ..core.state import TrainingState
from ..memory.reporting import build_report
from .base import AgentDecision, BaseAgent


class AdaptiveLRAgent(BaseAgent):
    """Reduce learning rate when the monitored metric's trend flattens out.

    The decision compares the first and last observations in a metric-history
    window. When history is unavailable, the agent uses observations buffered
    by ``observe``. With ``threshold_mode="rel"``, ``min_delta`` is a fraction of
    the absolute metric value at the start of the window. A zero start gives
    a zero threshold. Observations before ``min_steps`` contribute to the trend,
    but the first reduction is eligible only at that reported training step.
    """

    name = "adaptive-lr-agent"

    def __init__(
        self,
        patience: int = 3,
        reduce_factor: float = 0.5,
        min_delta: float = 1e-4,
        min_lr: float = 1e-5,
        *,
        metric: str | None = "loss",
        direction: str | None = "min",
        window: int | None = None,
        threshold_mode: str = "abs",
        min_steps: int = 0,
    ) -> None:
        if type(patience) is not int or patience <= 0:
            raise ValueError("AdaptiveLRAgent.patience must be greater than 0.")
        if direction is not None and (not isinstance(direction, str) or direction not in {"min", "max"}):
            raise ValueError("AdaptiveLRAgent.direction must be 'min' or 'max'.")
        for name, value in (("reduce_factor", reduce_factor), ("min_delta", min_delta), ("min_lr", min_lr)):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(float(value)):
                raise ValueError(f"AdaptiveLRAgent.{name} must be finite.")
        if not 0 < reduce_factor < 1 or min_delta < 0 or min_lr < 0:
            raise ValueError("AdaptiveLRAgent numeric configuration is out of range.")
        if window is not None and (type(window) is not int or window <= 0):
            raise ValueError("AdaptiveLRAgent.window must be a positive integer or null.")
        if metric is not None and (not isinstance(metric, str) or not metric):
            raise ValueError("AdaptiveLRAgent.metric must be a non-empty string or null.")
        if threshold_mode not in ("abs", "rel"):
            raise ValueError("AdaptiveLRAgent.threshold_mode must be abs or rel.")
        self.threshold_mode = threshold_mode
        if type(min_steps) is not int or min_steps < 0:
            raise ValueError("AdaptiveLRAgent.min_steps must be a non-negative integer.")
        self.min_steps = min_steps
        self.patience = patience
        self.reduce_factor = reduce_factor
        self.min_delta = min_delta
        self.min_lr = min_lr
        self.metric = metric
        self.direction = direction
        self.window = window
        self._set_checkpoint_config(self._configuration())
        self._recent_losses: list[float] = []
        self._memory_suggestions: list[dict[str, Any]] = []

    def receive_memory_suggestions(self, suggestions: list[dict[str, Any]]) -> None:
        self._memory_suggestions = list(suggestions)

    def _configuration(self) -> dict[str, Any]:
        return {
            "patience": self.patience,
            "reduce_factor": self.reduce_factor,
            "min_delta": self.min_delta,
            "min_lr": self.min_lr,
            "metric": self.metric,
            "direction": self.direction,
            "window": self.window,
            **({"threshold_mode": self.threshold_mode} if self.threshold_mode != "abs" else {}),
            **({"min_steps": self.min_steps} if self.min_steps else {}),
        }

    def checkpoint_state(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "base_state": super().checkpoint_state(),
            "configuration": self._configuration(),
            "recent_losses": list(self._recent_losses),
            "memory_suggestions": list(self._memory_suggestions),
        }

    def validate_checkpoint_state(self, state: Any) -> None:
        if not isinstance(state, dict) or set(state) != {
            "schema_version", "base_state", "configuration", "recent_losses", "memory_suggestions"
        } or type(state["schema_version"]) is not int or state["schema_version"] != 1:
            raise ValueError("AdaptiveLRAgent checkpoint state has an invalid shape or schema")
        super().validate_checkpoint_state(state["base_state"])
        config = state["configuration"]
        if not isinstance(config, dict) or set(config) - {"threshold_mode", "min_steps"} != {
            "patience", "reduce_factor", "min_delta", "min_lr", "metric", "direction", "window"
        }:
            raise ValueError("AdaptiveLRAgent checkpoint configuration is invalid")
        if config.get("threshold_mode", "abs") not in ("abs", "rel"):
            raise ValueError("AdaptiveLRAgent checkpoint threshold_mode is invalid")
        min_steps = config.get("min_steps", 0)
        if type(min_steps) is not int or min_steps < 0:
            raise ValueError("AdaptiveLRAgent checkpoint min_steps must be a non-negative integer")
        if type(config["patience"]) is not int or config["patience"] <= 0:
            raise ValueError("AdaptiveLRAgent checkpoint patience must be a positive integer")
        for key in ("reduce_factor", "min_delta", "min_lr"):
            value = config[key]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(float(value)):
                raise ValueError(f"AdaptiveLRAgent checkpoint {key} must be finite")
        if not 0 < config["reduce_factor"] < 1 or config["min_delta"] < 0 or config["min_lr"] < 0:
            raise ValueError("AdaptiveLRAgent checkpoint numeric configuration is out of range")
        if (
            (config["metric"] is not None and (not isinstance(config["metric"], str) or not config["metric"]))
            or (
                config["direction"] is not None
                and (not isinstance(config["direction"], str) or config["direction"] not in {"min", "max"})
            )
        ):
            raise ValueError("AdaptiveLRAgent checkpoint metric configuration is invalid")
        if config["window"] is not None and (type(config["window"]) is not int or config["window"] <= 0):
            raise ValueError("AdaptiveLRAgent checkpoint window must be a positive integer or null")
        recent = state["recent_losses"]
        effective_window = max(2, config["window"] or config["patience"] + 1)
        if not isinstance(recent, list) or len(recent) > effective_window:
            raise ValueError("AdaptiveLRAgent checkpoint recent_losses is invalid")
        if any(isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(float(value))
               for value in recent):
            raise ValueError("AdaptiveLRAgent checkpoint recent_losses must contain finite numbers")
        if not isinstance(state["memory_suggestions"], list) or any(
            not isinstance(item, dict) for item in state["memory_suggestions"]
        ):
            raise ValueError("AdaptiveLRAgent checkpoint memory_suggestions must be a list of objects")

    def load_checkpoint_state(self, state: Any) -> None:
        self.validate_checkpoint_state(state)
        super().load_checkpoint_state(state["base_state"])
        self.threshold_mode = state["configuration"].get("threshold_mode", "abs")
        self.min_steps = state["configuration"].get("min_steps", 0)
        for key, value in state["configuration"].items():
            setattr(self, key, value)
        self._set_checkpoint_config(self._configuration())
        self._recent_losses = [float(value) for value in state["recent_losses"]]
        self._memory_suggestions = [dict(item) for item in state["memory_suggestions"]]

    def _historical_action_score(self, state: TrainingState) -> float | None:
        for item in self._memory_suggestions:
            if item.get("action") == "adjust_learning_rate" and item.get("agent_name") in {None, self.name}:
                score = item.get("score")
                if isinstance(score, (int, float)):
                    return float(score)
        from ..orchestration.agent_shared import read_memory_prior

        prior = read_memory_prior(state=state)
        if prior is not None:
            return prior.score_for(agent_name=self.name, action="adjust_learning_rate")
        return None

    @property
    def _effective_window(self) -> int:
        window = self.window if self.window is not None else self.patience + 1
        return max(2, window)

    def observe(self, state: TrainingState) -> None:
        self._observe_metric(state, self.metric or "loss")

    def observe_with_goal(self, state: TrainingState, goal: Goal) -> None:
        self._observe_metric(state, self.metric or goal.primary_metric)

    def _observe_metric(self, state: TrainingState, metric: str) -> None:
        value = _finite_metric_value(state.metric(metric))
        if value is None:
            self._recent_losses.clear()
            return
        self._recent_losses.append(value)
        self._recent_losses = self._recent_losses[-self._effective_window :]

    def decide(self, graph: Graph, state: TrainingState) -> AgentDecision | None:
        return self._decide_for_goal(
            graph,
            state,
            metric=self.metric or "loss",
            direction=self.direction or "min",
        )

    def decide_with_goal(self, graph: Graph, state: TrainingState, goal: Goal) -> AgentDecision | None:
        return self._decide_for_goal(
            graph,
            state,
            metric=self.metric or goal.primary_metric,
            direction=self.direction or goal.direction,
        )

    def _decide_for_goal(
        self,
        graph: Graph,
        state: TrainingState,
        *,
        metric: str,
        direction: str,
    ) -> AgentDecision | None:
        if state.step < self.min_steps:
            return None
        current_value = _finite_metric_value(state.metric(metric))
        current_lr = _finite_metric_value(state.learning_rate)
        if current_value is None or current_lr is None or current_lr <= self.min_lr:
            return None
        window = self._effective_window
        endpoints = self._metric_endpoints(state, window, metric)
        if endpoints is None:
            return None
        start, end = endpoints
        trend = _finite_metric_value((end - start) / (window - 1))
        if trend is None:
            return None
        improvement_per_step = -trend if direction == "min" else trend
        improvement = improvement_per_step * (window - 1)
        threshold = self.min_delta * abs(start) if self.threshold_mode == "rel" else self.min_delta
        if improvement > threshold:
            return None
        prior_score = self._historical_action_score(state)
        effective_factor = self.reduce_factor
        if prior_score is not None and prior_score < -0.05:
            # Historical memory shows aggressive LR cuts in this context were harmful; soften the decay.
            effective_factor = min(0.95, 0.5 * (1.0 + self.reduce_factor))
        next_lr = max(self.min_lr, current_lr * effective_factor)
        if next_lr == current_lr:
            return None
        return AgentDecision(
            action="adjust_learning_rate",
            reason=f"{metric} trend flat over {window} steps (slope={trend:.3e})",
            payload={"learning_rate": next_lr},
        )

    def apply(self, graph: Graph, mutations: MutationProvider, decision: AgentDecision) -> None:
        # P0 fix: double-check min_lr before applying. The MutationHandler also
        # clamps, but this prevents the decision from being recorded with a
        # sub-min_lr value in the event log.
        lr = float(decision.payload["learning_rate"])
        clamped_lr = max(self.min_lr, lr)
        mutations.set_learning_rate(clamped_lr)

    def plan(self, goal: Goal) -> dict[str, Any]:
        return {
            "agent": self.name,
            "goal_metric": goal.primary_metric,
            "strategy": "reduce learning rate when the monitored metric trend flattens",
            "actions": ["adjust_learning_rate"],
            "metric": self.metric or goal.primary_metric,
            "direction": self.direction or goal.direction,
            "patience": self.patience,
            "window": self._effective_window,
            "threshold_mode": self.threshold_mode,
            "min_steps": self.min_steps,
            "min_delta": self.min_delta,
            "reduce_factor": self.reduce_factor,
            "min_lr": self.min_lr,
        }

    def _metric_endpoints(self, state: TrainingState, window: int, metric: str) -> tuple[float, float] | None:
        series = self._metric_history(state, metric)
        if series is not None and len(series) >= window:
            return series[-window][1], series[-1][1]
        if len(self._recent_losses) >= window:
            return self._recent_losses[-window], self._recent_losses[-1]
        return None

    def _metric_history(self, state: TrainingState, metric: str) -> list[tuple[int, float]] | None:
        return state.metric_history(metric)


class RecoveryAgent(BaseAgent):
    """Trigger checkpoint recovery when runtime diagnostics show a failure."""

    name = "recovery-agent"

    def decide(self, graph: Graph, state: TrainingState) -> AgentDecision | None:
        if state.status != "error":
            return None
        if not state.query("can_recover"):
            return None
        return AgentDecision(
            action="restore_checkpoint",
            reason="runtime entered error state and recovery is available",
        )

    def apply(self, graph: Graph, mutations: MutationProvider, decision: AgentDecision) -> None:
        restored = mutations.restore_latest_checkpoint()
        if restored:
            mutations.mark_recovered()

    def plan(self, goal: Goal) -> dict[str, Any]:
        return {
            "agent": self.name,
            "goal_metric": goal.primary_metric,
            "strategy": "restore from latest checkpoint when runtime enters an error state",
            "actions": ["restore_checkpoint"],
        }


class ReportAgent(BaseAgent):
    """Create a structured summary at the end of a run."""

    name = "report-agent"

    def decide(self, graph: Graph, state: TrainingState) -> AgentDecision | None:
        if state.status not in {"goal_reached", "max_steps_reached", "failed"}:
            return None
        return AgentDecision(
            action="record_report",
            reason="run reached a terminal state",
        )

    def apply(self, graph: Graph, mutations: MutationProvider, decision: AgentDecision) -> None:
        mutations.set_report(build_report(mutations.state, mutations.event_log, mutations.goal.primary_metric))

    def plan(self, goal: Goal) -> dict[str, Any]:
        return {
            "agent": self.name,
            "goal_metric": goal.primary_metric,
            "strategy": "summarize terminal run state",
            "actions": ["record_report"],
        }


class MemoryAgent(BaseAgent):
    """Persist experiment lineage into local memory after each step."""

    name = "memory-agent"

    def decide(self, graph: Graph, state: TrainingState) -> AgentDecision | None:
        return AgentDecision(
            action="persist_memory",
            reason="append latest structured state to experiment memory",
        )

    def apply(self, graph: Graph, mutations: MutationProvider, decision: AgentDecision) -> None:
        mutations.persist_memory()

    def plan(self, goal: Goal) -> dict[str, Any]:
        return {
            "agent": self.name,
            "goal_metric": goal.primary_metric,
            "strategy": "append structured state snapshots to experiment memory",
            "actions": ["persist_memory"],
        }
