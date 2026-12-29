"""Replay the learning rates consumed by an earlier training run."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from ..core.goal import Goal
from ..core.graph import Graph
from ..core.protocols import MutationProvider
from ..core.state import TrainingState
from ..ops.learning_rate import normalize_learning_rate
from .base import AgentDecision, BaseAgent


class FrozenLRAgent(BaseAgent):
    """Request the next rate in a fixed trace after each one-based observation.

    Initialize the optimizer with rates[0]. A report at step k can set rates[k]
    for the following interval. The reported step also indexes the trace after
    resume. Each request uses the normal mutation provider and intervention policy.
    """

    name = "frozen-lr-agent"

    def __init__(self, rates: Sequence[float]) -> None:
        if not isinstance(rates, Sequence) or isinstance(rates, (str, bytes, bytearray)) or len(rates) == 0:
            raise ValueError("FrozenLRAgent.rates must be a non-empty sequence")
        self._rates = tuple(normalize_learning_rate(rate) for rate in rates)
        self._set_checkpoint_config({"rates": list(self._rates)})

    def decide(self, graph: Graph, state: TrainingState) -> AgentDecision | None:
        if not 1 <= state.step < len(self._rates) or state.learning_rate is None:
            return None
        target = self._rates[state.step]
        if state.learning_rate == target:
            return None
        return AgentDecision(
            action="adjust_learning_rate",
            reason=f"frozen learning rate for step {state.step + 1}",
            payload={"learning_rate": target},
        )

    def apply(self, graph: Graph, mutations: MutationProvider, decision: AgentDecision) -> None:
        mutations.set_learning_rate(float(decision.payload["learning_rate"]))

    def plan(self, goal: Goal) -> dict[str, Any]:
        return {
            "agent": self.name,
            "strategy": "replay frozen learning rates",
            "steps": len(self._rates),
            "initial_lr": self._rates[0],
            "actions": ["adjust_learning_rate"],
        }
