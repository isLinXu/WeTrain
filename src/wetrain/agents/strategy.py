"""Training strategy agents: curriculum, hard-sample mining, optimizer switch, scheduler gamma."""

from __future__ import annotations

from math import isfinite
from typing import Any

from ..core.goal import Goal
from ..core.graph import Graph
from ..core.protocols import MutationProvider
from ..core.state import TrainingState
from ..governance.control_validation import normalize_native_control_value
from .base import AgentDecision, StatefulAgent


def _finite_float(name: str, value: Any) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number")
    try:
        normalized = float(value)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not isfinite(normalized):
        raise ValueError(f"{name} must be a finite number")
    return normalized


class CurriculumAgent(StatefulAgent):
    """Apply a simple curriculum mutation by scaling input difficulty."""

    name = "curriculum-agent"

    def __init__(self, trigger_loss: float, difficulty_scale: float, *, cooldown_steps: int = 0) -> None:
        super().__init__(cooldown_steps=cooldown_steps)
        self.trigger_loss = _finite_float("trigger_loss", trigger_loss)
        self.difficulty_scale = normalize_native_control_value("set_data_curriculum", difficulty_scale)
        self._set_checkpoint_config({
            "trigger_loss": self.trigger_loss,
            "difficulty_scale": self.difficulty_scale,
            "cooldown_steps": self.cooldown_steps,
        })

    def decide(self, graph: Graph, state: TrainingState) -> AgentDecision | None:
        if not self._ready_to_act(state):
            return None
        loss = state.metric("loss")
        current_scale = state.query("difficulty_scale")
        if loss is None:
            self._mark_no_action(state)
            return None
        if current_scale == self.difficulty_scale:
            self._mark_no_action(state)
            return None
        if loss < self.trigger_loss:
            self._mark_no_action(state)
            return None
        self._mark_deciding(state)
        return AgentDecision(
            action="set_data_curriculum",
            reason=f"loss {loss:.4f} exceeded threshold {self.trigger_loss:.4f}",
            payload={"difficulty_scale": float(self.difficulty_scale)},
        )

    def apply(self, graph: Graph, mutations: MutationProvider, decision: AgentDecision) -> None:
        mutations.set_data_curriculum(difficulty_scale=self.difficulty_scale)
        self._mark_action_applied(mutations, decision.action)

    def plan(self, goal: Goal) -> dict[str, Any]:
        return {
            "agent": self.name,
            "goal_metric": goal.primary_metric,
            "strategy": "set data curriculum when loss crosses threshold",
            "actions": ["set_data_curriculum"],
            "trigger_loss": self.trigger_loss,
            "difficulty_scale": self.difficulty_scale,
            **self._stateful_plan(),
        }


class HardSampleMiningAgent(StatefulAgent):
    """Increase weight on harder samples at runtime."""

    name = "hard-sample-agent"

    def __init__(self, trigger_loss: float, hard_sample_weight: float, *, cooldown_steps: int = 0) -> None:
        super().__init__(cooldown_steps=cooldown_steps)
        self.trigger_loss = _finite_float("trigger_loss", trigger_loss)
        self.hard_sample_weight = normalize_native_control_value("set_hard_sample_weight", hard_sample_weight)
        self._set_checkpoint_config({
            "trigger_loss": self.trigger_loss,
            "hard_sample_weight": self.hard_sample_weight,
            "cooldown_steps": self.cooldown_steps,
        })

    def decide(self, graph: Graph, state: TrainingState) -> AgentDecision | None:
        if not self._ready_to_act(state):
            return None
        loss = state.metric("loss")
        current_weight = state.query("hard_sample_weight")
        if loss is None:
            self._mark_no_action(state)
            return None
        if current_weight == self.hard_sample_weight:
            self._mark_no_action(state)
            return None
        if loss < self.trigger_loss:
            self._mark_no_action(state)
            return None
        self._mark_deciding(state)
        return AgentDecision(
            action="set_hard_sample_weight",
            reason=f"loss {loss:.4f} exceeded threshold {self.trigger_loss:.4f}",
            payload={"hard_sample_weight": float(self.hard_sample_weight)},
        )

    def apply(self, graph: Graph, mutations: MutationProvider, decision: AgentDecision) -> None:
        mutations.set_hard_sample_weight(self.hard_sample_weight)
        self._mark_action_applied(mutations, decision.action)

    def plan(self, goal: Goal) -> dict[str, Any]:
        return {
            "agent": self.name,
            "goal_metric": goal.primary_metric,
            "strategy": "increase hard-sample weighting when loss crosses threshold",
            "actions": ["set_hard_sample_weight"],
            "trigger_loss": self.trigger_loss,
            "hard_sample_weight": self.hard_sample_weight,
            **self._stateful_plan(),
        }


class SwitchOptimizerAgent(StatefulAgent):
    """Switch optimizer strategy when loss crosses a threshold."""

    name = "switch-optimizer-agent"

    def __init__(
        self,
        target_optimizer: str,
        trigger_loss: float,
        learning_rate: float | None = None,
        cooldown_steps: int = 0,
        **optimizer_kwargs: Any,
    ) -> None:
        super().__init__(cooldown_steps=cooldown_steps)
        self.target_optimizer = target_optimizer
        self.trigger_loss = trigger_loss
        self.learning_rate = learning_rate
        self.optimizer_kwargs = optimizer_kwargs
        self._set_checkpoint_config({
            "target_optimizer": target_optimizer,
            "trigger_loss": trigger_loss,
            "learning_rate": learning_rate,
            "optimizer_kwargs": optimizer_kwargs,
            "cooldown_steps": self.cooldown_steps,
        })

    def decide(self, graph: Graph, state: TrainingState) -> AgentDecision | None:
        if not self._ready_to_act(state):
            return None
        loss = state.metric("loss")
        if loss is None or loss < self.trigger_loss:
            self._mark_no_action(state)
            return None
        current_optimizer = str(graph.get("optimizer").config.get("name", "")).lower()
        if current_optimizer == self.target_optimizer.lower():
            self._mark_no_action(state)
            return None
        payload = dict(self.optimizer_kwargs)
        payload["optimizer"] = self.target_optimizer
        if self.learning_rate is not None:
            payload["learning_rate"] = self.learning_rate
        self._mark_deciding(state)
        return AgentDecision(
            action="switch_optimizer",
            reason=f"loss {loss:.4f} exceeded threshold {self.trigger_loss:.4f}",
            payload=payload,
        )

    def apply(self, graph: Graph, mutations: MutationProvider, decision: AgentDecision) -> None:
        payload = dict(decision.payload)
        optimizer = str(payload.pop("optimizer"))
        learning_rate = payload.pop("learning_rate", self.learning_rate)
        mutations.switch_optimizer(optimizer, learning_rate=learning_rate, **payload)
        self._mark_action_applied(mutations, decision.action)

    def plan(self, goal: Goal) -> dict[str, Any]:
        return {
            "agent": self.name,
            "goal_metric": goal.primary_metric,
            "strategy": f"switch optimizer to {self.target_optimizer} when loss crosses threshold",
            "actions": ["switch_optimizer"],
            "target_optimizer": self.target_optimizer,
            "trigger_loss": self.trigger_loss,
            "learning_rate": self.learning_rate,
            "optimizer_kwargs": dict(self.optimizer_kwargs),
            **self._stateful_plan(),
        }


class SchedulerGammaAgent(StatefulAgent):
    """Mutate StepLR gamma when loss crosses a threshold."""

    name = "scheduler-gamma-agent"

    def __init__(self, trigger_loss: float, gamma: float, *, cooldown_steps: int = 0) -> None:
        super().__init__(cooldown_steps=cooldown_steps)
        self.trigger_loss = _finite_float("trigger_loss", trigger_loss)
        self.gamma = normalize_native_control_value("adjust_scheduler_gamma", gamma)
        self._set_checkpoint_config({
            "trigger_loss": self.trigger_loss,
            "gamma": self.gamma,
            "cooldown_steps": self.cooldown_steps,
        })

    def decide(self, graph: Graph, state: TrainingState) -> AgentDecision | None:
        if not self._ready_to_act(state):
            return None
        optimizer_config = graph.get("optimizer").config
        if optimizer_config.get("scheduler") != "StepLR":
            self._mark_no_action(state)
            return None
        current_gamma = optimizer_config.get("scheduler_gamma", state.query("scheduler_gamma"))
        if self._same_number(current_gamma, self.gamma):
            self._mark_no_action(state)
            return None
        loss = state.metric("loss")
        if loss is None or loss < self.trigger_loss:
            self._mark_no_action(state)
            return None
        self._mark_deciding(state)
        return AgentDecision(
            action="set_scheduler_gamma",
            reason=f"loss {loss:.4f} exceeded threshold {self.trigger_loss:.4f}",
            payload={"gamma": self.gamma},
        )

    def apply(self, graph: Graph, mutations: MutationProvider, decision: AgentDecision) -> None:
        mutations.set_scheduler_gamma(float(decision.payload["gamma"]))
        self._mark_action_applied(mutations, decision.action)

    def plan(self, goal: Goal) -> dict[str, Any]:
        return {
            "agent": self.name,
            "goal_metric": goal.primary_metric,
            "strategy": "mutate StepLR gamma when loss crosses threshold",
            "actions": ["set_scheduler_gamma"],
            "trigger_loss": self.trigger_loss,
            "gamma": self.gamma,
            **self._stateful_plan(),
        }

    def _same_number(self, left: Any, right: float) -> bool:
        if left is None or isinstance(left, bool):
            return False
        try:
            return float(left) == float(right)
        except (TypeError, ValueError):
            return False
