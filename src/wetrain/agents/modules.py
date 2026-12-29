"""Module-level agents: freeze, unfreeze, inject/remove LoRA."""

from __future__ import annotations

from typing import Any

from ..core.goal import Goal
from ..core.graph import Graph
from ..core.protocols import MutationProvider
from ..core.state import TrainingState
from .base import AgentDecision, StatefulAgent


class FreezeModuleAgent(StatefulAgent):
    """Freeze selected modules when loss becomes unstable."""

    name = "freeze-module-agent"

    def __init__(
        self,
        module_names: list[str],
        loss_threshold: float,
        min_trainable_params: int = 1,
        *,
        cooldown_steps: int = 0,
    ) -> None:
        super().__init__(cooldown_steps=cooldown_steps)
        self.module_names = module_names
        self.loss_threshold = loss_threshold
        self.min_trainable_params = min_trainable_params
        self._set_checkpoint_config({
            "module_names": module_names,
            "loss_threshold": loss_threshold,
            "min_trainable_params": min_trainable_params,
            "cooldown_steps": self.cooldown_steps,
        })

    def decide(self, graph: Graph, state: TrainingState) -> AgentDecision | None:
        if not self._ready_to_act(state):
            return None
        frozen_names = state.query("frozen_parameter_names") or []
        if self._all_module_parameters_seen(self.module_names, frozen_names):
            self._mark_no_action(state)
            return None
        loss = state.metric("loss")
        trainable_parameter_count = state.metric("trainable_parameter_count")
        if loss is None or trainable_parameter_count is None:
            self._mark_no_action(state)
            return None
        if loss < self.loss_threshold:
            self._mark_no_action(state)
            return None
        if trainable_parameter_count <= self.min_trainable_params:
            self._mark_no_action(state)
            return None
        self._mark_deciding(state)
        return AgentDecision(
            action="freeze_modules",
            reason=f"loss {loss:.4f} exceeded threshold {self.loss_threshold:.4f}",
            payload={"module_count": float(len(self.module_names))},
        )

    def apply(self, graph: Graph, mutations: MutationProvider, decision: AgentDecision) -> None:
        frozen = mutations.freeze_modules(self.module_names)
        if frozen:
            self._mark_action_applied(mutations, decision.action)
            mutations.set_diagnostic("frozen_parameters", frozen)

    def plan(self, goal: Goal) -> dict[str, Any]:
        return {
            "agent": self.name,
            "goal_metric": goal.primary_metric,
            "strategy": "freeze selected modules when loss crosses threshold",
            "actions": ["freeze_modules"],
            "module_names": list(self.module_names),
            "loss_threshold": self.loss_threshold,
            "min_trainable_params": self.min_trainable_params,
            **self._stateful_plan(),
        }


class UnfreezeModuleAgent(StatefulAgent):
    """Unfreeze selected modules once training stabilizes."""

    name = "unfreeze-module-agent"

    def __init__(self, module_names: list[str], loss_threshold: float, *, cooldown_steps: int = 0) -> None:
        super().__init__(cooldown_steps=cooldown_steps)
        self.module_names = module_names
        self.loss_threshold = loss_threshold
        self._set_checkpoint_config({
            "module_names": module_names,
            "loss_threshold": loss_threshold,
            "cooldown_steps": self.cooldown_steps,
        })

    def decide(self, graph: Graph, state: TrainingState) -> AgentDecision | None:
        if not self._ready_to_act(state):
            return None
        frozen_names = state.query("frozen_parameter_names") or []
        if not frozen_names:
            self._mark_no_action(state)
            return None
        if not self._any_module_parameter_seen(self.module_names, frozen_names):
            self._mark_no_action(state)
            return None
        loss = state.metric("loss")
        if loss is None or loss > self.loss_threshold:
            self._mark_no_action(state)
            return None
        self._mark_deciding(state)
        return AgentDecision(
            action="unfreeze_modules",
            reason=f"loss {loss:.4f} dropped below threshold {self.loss_threshold:.4f}",
            payload={"module_count": float(len(self.module_names))},
        )

    def apply(self, graph: Graph, mutations: MutationProvider, decision: AgentDecision) -> None:
        unfrozen = mutations.unfreeze_modules(self.module_names)
        if unfrozen:
            self._mark_action_applied(mutations, decision.action)
            mutations.set_diagnostic("unfrozen_parameters", unfrozen)

    def plan(self, goal: Goal) -> dict[str, Any]:
        return {
            "agent": self.name,
            "goal_metric": goal.primary_metric,
            "strategy": "unfreeze selected modules when loss drops below threshold",
            "actions": ["unfreeze_modules"],
            "module_names": list(self.module_names),
            "loss_threshold": self.loss_threshold,
            **self._stateful_plan(),
        }


class InjectLoRAAgent(StatefulAgent):
    """Inject LoRA adapters into selected linear modules."""

    name = "inject-lora-agent"

    def __init__(
        self,
        module_names: list[str],
        loss_threshold: float,
        rank: int = 2,
        alpha: float = 1.0,
        *,
        cooldown_steps: int = 0,
    ) -> None:
        super().__init__(cooldown_steps=cooldown_steps)
        self.module_names = module_names
        self.loss_threshold = loss_threshold
        self.rank = rank
        self.alpha = alpha
        self._set_checkpoint_config({
            "module_names": module_names,
            "loss_threshold": loss_threshold,
            "rank": rank,
            "alpha": alpha,
            "cooldown_steps": self.cooldown_steps,
        })

    def decide(self, graph: Graph, state: TrainingState) -> AgentDecision | None:
        if not self._ready_to_act(state):
            return None
        active_adapters = state.query("active_adapters") or {}
        if active_adapters:
            self._mark_no_action(state)
            return None
        loss = state.metric("loss")
        if loss is None or loss < self.loss_threshold:
            self._mark_no_action(state)
            return None
        self._mark_deciding(state)
        return AgentDecision(
            action="inject_adapters",
            reason=f"loss {loss:.4f} exceeded threshold {self.loss_threshold:.4f}",
            payload={"rank": float(self.rank), "alpha": float(self.alpha)},
        )

    def apply(self, graph: Graph, mutations: MutationProvider, decision: AgentDecision) -> None:
        injected = mutations.inject_adapters(self.module_names, rank=self.rank, alpha=self.alpha)
        if injected:
            self._mark_action_applied(mutations, decision.action)
            mutations.set_diagnostic("injected_adapters", injected)

    def plan(self, goal: Goal) -> dict[str, Any]:
        return {
            "agent": self.name,
            "goal_metric": goal.primary_metric,
            "strategy": "inject LoRA adapters when loss crosses threshold",
            "actions": ["inject_adapters"],
            "module_names": list(self.module_names),
            "loss_threshold": self.loss_threshold,
            "rank": self.rank,
            "alpha": self.alpha,
            **self._stateful_plan(),
        }


class RemoveLoRAAgent(StatefulAgent):
    """Remove active LoRA adapters after training stabilizes."""

    name = "remove-lora-agent"

    def __init__(self, module_names: list[str], loss_threshold: float, *, cooldown_steps: int = 0) -> None:
        super().__init__(cooldown_steps=cooldown_steps)
        self.module_names = module_names
        self.loss_threshold = loss_threshold
        self._set_checkpoint_config({
            "module_names": module_names,
            "loss_threshold": loss_threshold,
            "cooldown_steps": self.cooldown_steps,
        })

    def decide(self, graph: Graph, state: TrainingState) -> AgentDecision | None:
        if not self._ready_to_act(state):
            return None
        active_adapters = state.query("active_adapters") or {}
        if not active_adapters:
            self._mark_no_action(state)
            return None
        loss = state.metric("loss")
        if loss is None or loss > self.loss_threshold:
            self._mark_no_action(state)
            return None
        self._mark_deciding(state)
        return AgentDecision(
            action="remove_adapters",
            reason=f"loss {loss:.4f} dropped below threshold {self.loss_threshold:.4f}",
            payload={},
        )

    def apply(self, graph: Graph, mutations: MutationProvider, decision: AgentDecision) -> None:
        removed = mutations.remove_adapters(self.module_names)
        if removed:
            self._mark_action_applied(mutations, decision.action)
            mutations.set_diagnostic("removed_adapters", removed)

    def plan(self, goal: Goal) -> dict[str, Any]:
        return {
            "agent": self.name,
            "goal_metric": goal.primary_metric,
            "strategy": "remove LoRA adapters when loss drops below threshold",
            "actions": ["remove_adapters"],
            "module_names": list(self.module_names),
            "loss_threshold": self.loss_threshold,
            **self._stateful_plan(),
        }
