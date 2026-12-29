"""Defensive safety guards reacting to optimizer instability.

These agents watch the gradient / loss signal and step in when training is
becoming unstable — either by reducing the learning rate or rolling back to the
latest checkpoint.
"""

from __future__ import annotations

from math import isfinite
from typing import Any

from ..agents import AgentDecision, BaseAgent
from ..core.goal import Goal
from ..core.graph import Graph
from ..core.protocols import MutationProvider
from ..core.state import TrainingState


class _CooldownCheckpointAgent(BaseAgent):
    """Persist guard cooldowns alongside any attached policy-adapter state."""

    def checkpoint_state(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "base_state": BaseAgent.checkpoint_state(self),
            "last_action_step": self._last_action_step,
        }

    def validate_checkpoint_state(self, state: Any) -> None:
        if not isinstance(state, dict) or set(state) != {
            "schema_version", "base_state", "last_action_step"
        } or type(state["schema_version"]) is not int or state["schema_version"] != 1:
            raise ValueError(f"{self.__class__.__name__} checkpoint state has an invalid shape or schema")
        BaseAgent.validate_checkpoint_state(self, state["base_state"])
        step = state["last_action_step"]
        if step is not None and (type(step) is not int or step < 0):
            raise ValueError(f"{self.__class__.__name__} checkpoint last_action_step must be non-negative or null")

    def load_checkpoint_state(self, state: Any) -> None:
        self.validate_checkpoint_state(state)
        BaseAgent.load_checkpoint_state(self, state["base_state"])
        self._last_action_step = state["last_action_step"]


class GradientHealthAgent(_CooldownCheckpointAgent):
    """Reduce learning rate when gradient norm becomes non-finite or too large."""

    name = "gradient-health-agent"

    def __init__(
        self,
        *,
        max_gradient_norm: float,
        reduce_factor: float = 0.5,
        min_lr: float = 1e-6,
        cooldown_steps: int = 1,
    ) -> None:
        if max_gradient_norm <= 0:
            raise ValueError("GradientHealthAgent.max_gradient_norm must be greater than 0.")
        if not 0 < reduce_factor < 1:
            raise ValueError("GradientHealthAgent.reduce_factor must be between 0 and 1.")
        self.max_gradient_norm = max_gradient_norm
        self.reduce_factor = reduce_factor
        self.min_lr = min_lr
        self.cooldown_steps = max(0, cooldown_steps)
        self._last_action_step: int | None = None
        self._set_checkpoint_config({
            "max_gradient_norm": max_gradient_norm,
            "reduce_factor": reduce_factor,
            "min_lr": min_lr,
            "cooldown_steps": self.cooldown_steps,
        })

    def decide(self, graph: Graph, state: TrainingState) -> AgentDecision | None:
        if self._last_action_step is not None and state.step - self._last_action_step < self.cooldown_steps:
            return None
        current_lr = state.learning_rate
        if current_lr is None or current_lr <= self.min_lr:
            return None
        gradient_norm = state.query("gradient_norm")
        if not isinstance(gradient_norm, (int, float)) or isinstance(gradient_norm, bool):
            return None
        gradient_norm = float(gradient_norm)
        unhealthy = (not isfinite(gradient_norm)) or gradient_norm > self.max_gradient_norm
        if not unhealthy:
            return None
        next_lr = max(self.min_lr, float(current_lr) * self.reduce_factor)
        return AgentDecision(
            action="adjust_learning_rate",
            reason=f"gradient_norm={gradient_norm} exceeded safe bound {self.max_gradient_norm}",
            payload={"learning_rate": next_lr, "gradient_norm": gradient_norm},
        )

    def apply(self, graph: Graph, mutations: MutationProvider, decision: AgentDecision) -> None:
        mutations.set_learning_rate(float(decision.payload["learning_rate"]))
        self._last_action_step = mutations.state.step
        mutations.set_diagnostic("gradient_health_action", dict(decision.payload))

    def plan(self, goal: Goal) -> dict[str, Any]:
        return {
            "agent": self.name,
            "goal_metric": goal.primary_metric,
            "strategy": "reduce learning rate when gradient health degrades",
            "actions": ["adjust_learning_rate"],
            "max_gradient_norm": self.max_gradient_norm,
            "reduce_factor": self.reduce_factor,
            "min_lr": self.min_lr,
            "cooldown_steps": self.cooldown_steps,
        }


class GradientExplosionGuard(_CooldownCheckpointAgent):
    """Pre-emptively reduce learning rate when gradient norm trends upward.

    This complements :class:`GradientHealthAgent`, which reacts to an
    *instantaneous* gradient-norm threshold breach. ``GradientExplosionGuard``
    instead watches the windowed *trend* (slope per step) of ``gradient_norm``
    and steps in while the norm is still climbing, before it explodes.
    """

    name = "gradient-explosion-guard"

    def __init__(
        self,
        *,
        max_trend: float,
        window: int = 3,
        min_gradient_norm: float = 0.0,
        reduce_factor: float = 0.5,
        min_lr: float = 1e-6,
        cooldown_steps: int = 1,
    ) -> None:
        if max_trend <= 0:
            raise ValueError("GradientExplosionGuard.max_trend must be greater than 0.")
        if window < 2:
            raise ValueError("GradientExplosionGuard.window must be at least 2.")
        if not 0 < reduce_factor < 1:
            raise ValueError("GradientExplosionGuard.reduce_factor must be between 0 and 1.")
        self.max_trend = max_trend
        self.window = window
        self.min_gradient_norm = min_gradient_norm
        self.reduce_factor = reduce_factor
        self.min_lr = min_lr
        self.cooldown_steps = max(0, cooldown_steps)
        self._last_action_step: int | None = None
        self._set_checkpoint_config({
            "max_trend": max_trend,
            "window": window,
            "min_gradient_norm": min_gradient_norm,
            "reduce_factor": reduce_factor,
            "min_lr": min_lr,
            "cooldown_steps": self.cooldown_steps,
        })

    def decide(self, graph: Graph, state: TrainingState) -> AgentDecision | None:
        if self._last_action_step is not None and state.step - self._last_action_step < self.cooldown_steps:
            return None
        current_lr = state.learning_rate
        if current_lr is None or current_lr <= self.min_lr:
            return None
        series = state.metric_history("gradient_norm")
        if series is None or len(series) < self.window:
            return None
        recent = series[-self.window :]
        trend = (recent[-1][1] - recent[0][1]) / max(len(recent) - 1, 1)
        if not isinstance(trend, (int, float)) or isinstance(trend, bool):
            return None
        trend = float(trend)
        if not isfinite(trend) or trend <= self.max_trend:
            return None
        latest = recent[-1][1]
        if isinstance(latest, (int, float)) and not isinstance(latest, bool):
            if float(latest) < self.min_gradient_norm:
                return None
        next_lr = max(self.min_lr, float(current_lr) * self.reduce_factor)
        return AgentDecision(
            action="adjust_learning_rate",
            reason=f"gradient_norm rising (slope={trend:.3e}) above safe trend {self.max_trend:.3e}",
            payload={"learning_rate": next_lr, "gradient_norm_trend": trend},
        )

    def apply(self, graph: Graph, mutations: MutationProvider, decision: AgentDecision) -> None:
        mutations.set_learning_rate(float(decision.payload["learning_rate"]))
        self._last_action_step = mutations.state.step
        mutations.set_diagnostic("gradient_explosion_guard_action", dict(decision.payload))

    def plan(self, goal: Goal) -> dict[str, Any]:
        return {
            "agent": self.name,
            "goal_metric": goal.primary_metric,
            "strategy": "reduce learning rate when gradient norm trends upward",
            "actions": ["adjust_learning_rate"],
            "max_trend": self.max_trend,
            "window": self.window,
            "min_gradient_norm": self.min_gradient_norm,
            "reduce_factor": self.reduce_factor,
            "min_lr": self.min_lr,
            "cooldown_steps": self.cooldown_steps,
        }


class LossSpikeRollbackAgent(_CooldownCheckpointAgent):
    """Restore the latest checkpoint when the loss spikes in a single step.

    Pairs with the automatic :class:`RollbackGuard`: where the guard reverts a
    *tracked agent decision* after a regression window, this agent reacts to a
    sudden single-step loss jump (e.g. a divergence or a bad batch) by actively
    rolling the run back to the most recent good checkpoint.
    """

    name = "loss-spike-rollback-agent"

    def __init__(
        self,
        *,
        metric: str = "loss",
        spike_threshold: float,
        relative: bool = False,
        min_steps: int = 1,
        cooldown_steps: int = 1,
    ) -> None:
        if spike_threshold <= 0:
            raise ValueError("LossSpikeRollbackAgent.spike_threshold must be greater than 0.")
        self.metric = metric
        self.spike_threshold = spike_threshold
        self.relative = relative
        self.min_steps = max(0, min_steps)
        self.cooldown_steps = max(0, cooldown_steps)
        self._last_action_step: int | None = None
        self._set_checkpoint_config({
            "metric": metric,
            "spike_threshold": spike_threshold,
            "relative": relative,
            "min_steps": self.min_steps,
            "cooldown_steps": self.cooldown_steps,
        })

    def decide(self, graph: Graph, state: TrainingState) -> AgentDecision | None:
        if state.step < self.min_steps:
            return None
        if self._last_action_step is not None and state.step - self._last_action_step < self.cooldown_steps:
            return None
        if not state.query("can_recover"):
            return None
        series = state.metric_history(self.metric)
        if series is None or len(series) < 2:
            return None
        previous = series[-2][1]
        latest = series[-1][1]
        if not isfinite(latest):
            # A NaN/inf loss is itself a spike worth rolling back.
            jump = float("inf")
        else:
            jump = latest - previous
        threshold = self.spike_threshold * abs(previous) if self.relative else self.spike_threshold
        if jump <= threshold:
            return None
        return AgentDecision(
            action="restore_checkpoint",
            reason=f"{self.metric} spiked from {previous:.4f} to {latest:.4f}",
            payload={"metric": self.metric, "previous": float(previous), "latest": float(latest)},
        )

    def apply(self, graph: Graph, mutations: MutationProvider, decision: AgentDecision) -> None:
        restored = mutations.restore_latest_checkpoint()
        if restored:
            mutations.mark_recovered()
            self._last_action_step = mutations.state.step
            mutations.set_diagnostic("loss_spike_rollback", dict(decision.payload))

    def plan(self, goal: Goal) -> dict[str, Any]:
        return {
            "agent": self.name,
            "goal_metric": goal.primary_metric,
            "strategy": "restore latest checkpoint when the monitored metric spikes",
            "actions": ["restore_checkpoint"],
            "metric": self.metric,
            "spike_threshold": self.spike_threshold,
            "relative": self.relative,
            "min_steps": self.min_steps,
            "cooldown_steps": self.cooldown_steps,
        }
