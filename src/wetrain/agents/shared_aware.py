"""Agents that consume SharedAgentBus snapshots."""

from __future__ import annotations

from typing import Any

from ..core.goal import Goal
from ..core.graph import Graph
from ..core.protocols import MutationProvider
from ..core.state import TrainingState
from ..orchestration.agent_shared import AgentSharedState, SharedTopic, read_stage_machine
from .base import AgentDecision, BaseAgent


class SharedPhaseAwareLRAgent(BaseAgent):
    """Reduce LR only when a shared ``stage_machine`` phase is in an allow-list.

    Demonstrates decide-time inter-agent sharing: this agent never talks to
    :class:`~wetrain.agents.stage_machine.StageMachineAgent` directly — it only
    reads typed :func:`~wetrain.agent_shared.read_stage_machine` snapshots.
    """

    name = "shared-phase-aware-lr-agent"

    def __init__(
        self,
        *,
        allowed_phases: tuple[str, ...] = ("plateau_watch", "aggressive_reduce"),
        reduce_factor: float = 0.5,
        min_lr: float = 1e-5,
        min_stall_steps: int = 1,
    ) -> None:
        if not 0 < reduce_factor < 1:
            raise ValueError("SharedPhaseAwareLRAgent.reduce_factor must be in (0, 1).")
        self.allowed_phases = tuple(allowed_phases)
        self.reduce_factor = float(reduce_factor)
        self.min_lr = float(min_lr)
        self.min_stall_steps = max(0, int(min_stall_steps))
        self._shared: AgentSharedState | None = None
        self._set_checkpoint_config({
            "allowed_phases": self.allowed_phases,
            "reduce_factor": self.reduce_factor,
            "min_lr": self.min_lr,
            "min_stall_steps": self.min_stall_steps,
        })

    def receive_shared_state(self, shared: AgentSharedState) -> None:
        self._shared = shared

    def decide(self, graph: Graph, state: TrainingState) -> AgentDecision | None:
        typed = read_stage_machine(self._shared, state=state)
        if typed is None:
            return None
        phase = typed.phase
        stall = typed.stall_steps
        if phase not in self.allowed_phases:
            return None
        if stall < self.min_stall_steps and phase == "plateau_watch":
            return None
        current_lr = state.learning_rate
        if current_lr is None or current_lr <= self.min_lr:
            return None
        next_lr = max(self.min_lr, float(current_lr) * self.reduce_factor)
        if next_lr >= float(current_lr):
            return None
        return AgentDecision(
            action="adjust_learning_rate",
            reason=(
                f"shared {SharedTopic.STAGE_MACHINE} phase={phase} "
                f"stall={stall} allows LR reduce (factor={self.reduce_factor})"
            ),
            payload={
                "learning_rate": float(next_lr),
                "shared_phase": phase,
                "stall_steps": stall,
                "shared_schema_version": typed.schema_version,
            },
        )

    def apply(self, graph: Graph, mutations: MutationProvider, decision: AgentDecision) -> None:
        mutations.set_learning_rate(float(decision.payload["learning_rate"]))

    def plan(self, goal: Goal) -> dict[str, Any]:
        return {
            "agent": self.name,
            "goal_metric": goal.primary_metric,
            "strategy": "reduce LR only when shared stage_machine phase is allowed",
            "actions": ["adjust_learning_rate"],
            "allowed_phases": list(self.allowed_phases),
            "reduce_factor": self.reduce_factor,
            "min_lr": self.min_lr,
            "min_stall_steps": self.min_stall_steps,
            "shared_topic": SharedTopic.STAGE_MACHINE,
        }


__all__ = ["SharedPhaseAwareLRAgent"]
