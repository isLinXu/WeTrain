"""Shared context and helpers for the agent orchestrator mixins.

The orchestrator is decomposed into cohesive mixins that all share the same
attribute contract and a handful of low-level helpers defined here:

- :class:`AgentRuntimeServices` bundles the per-step runtime handles.
- :class:`OrchestratorContext` declares the orchestrator's configuration
  attributes and implements cross-cutting helpers (``agent_name``,
  ``record_error``) plus stub signatures for the apply-phase methods so the
  decide-phase mixin can type-check calls across the split.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from ..agents import AgentDecision
from ..core.events import EventLog
from ..core.goal import Goal
from ..core.graph import Graph
from ..core.state import TrainingState
from ..governance import InterventionPolicy, InterventionTracker
from ..governance.mutation_handler import MutationHandler
from ..governance.rollback_guard import RollbackGuard
from ..governance.supervisor import HumanSupervisor
from ..torch.distributed_decision import DecisionTransport, LocalDecisionTransport
from .agent_shared import AgentSharedState, SharedAgentBus
from .async_agent import AsyncAgentConfig
from .coordination import RuntimeAgentCoordinator, RuntimeBlackboard


@dataclass(slots=True)
class AgentRuntimeServices:
    graph: Graph
    state: TrainingState
    goal: Goal
    event_log: EventLog
    # Internal mutation target. ApplyMixin wraps this in an AgentMutationView
    # before it reaches any Agent.apply implementation.
    mutations: Any
    rollback_guard: RollbackGuard
    learning_rate: Callable[[], float | None]
    decision_transport: DecisionTransport = field(default_factory=LocalDecisionTransport)
    memory_retriever: Any | None = None
    shared: AgentSharedState | None = None
    mutation_handler: MutationHandler | None = None


class OrchestratorContext:
    """Attribute contract and shared helpers for orchestrator mixins.

    Concrete configuration is provided by :class:`AgentOrchestrator` (a
    dataclass). This base only declares the attribute *types* so mixins can be
    type-checked independently, and implements helpers used across phases.
    """

    coordinator: RuntimeAgentCoordinator
    blackboard: RuntimeBlackboard
    shared_bus: SharedAgentBus
    supervisor: HumanSupervisor | None
    intervention_policy: InterventionPolicy | None
    intervention_tracker: InterventionTracker
    async_config: AsyncAgentConfig | None

    def agent_name(self, agent: Any) -> str:
        return str(getattr(agent, "name", agent.__class__.__name__))

    def is_stale_observation(
        self, services: AgentRuntimeServices, *, agent_name: str,
        observed_step: int | None, timeline_id: str | None, action: str | None,
    ) -> bool:
        max_staleness = self.async_config.max_staleness if self.async_config is not None else None
        staleness = services.state.step - observed_step if observed_step is not None else None
        if timeline_id is None:
            reason = "missing_timeline"
        elif timeline_id != services.state.timeline_id:
            reason = "timeline_changed"
        elif staleness is None:
            reason = "missing_observed_step"
        elif staleness < 0:
            reason = "future_observation"
        elif max_staleness is not None and staleness > max_staleness:
            reason = "age_exceeded"
        else:
            return False
        services.state.diagnostics["stale_decisions"] = int(services.state.diagnostics.get("stale_decisions", 0)) + 1
        services.event_log.emit(
            "agent_decision_stale", f"{agent_name} observation rejected: {reason}",
            step=services.state.step, observed_step=observed_step, staleness=staleness,
            max_staleness=max_staleness, action=action, reason=reason,
            observed_timeline_id=timeline_id, current_timeline_id=services.state.timeline_id,
        )
        return True

    def record_error(
        self,
        agent: Any,
        phase: str,
        exc: Exception,
        services: AgentRuntimeServices,
        *,
        action: str | None = None,
        payload: dict[str, Any] | None = None,
    ) -> None:
        agent_name = self.agent_name(agent)
        error = {
            "agent": agent_name,
            "phase": phase,
            "exception": repr(exc),
            "action": action,
            "step": services.state.step,
        }
        errors = list(services.state.diagnostics.get("agent_errors", []))
        errors.append(error)
        services.state.diagnostics["agent_errors"] = errors
        services.event_log.emit(
            "agent_error",
            f"{agent_name} failed during {phase}",
            step=services.state.step,
            exception=repr(exc),
            action=action,
            payload=payload or {},
        )

    # --- Apply-phase surface (implemented by ApplyMixin) -------------------
    # Declared here so the decide-phase mixin can call across the split with
    # full type information.

    def apply_agent_decision(
        self,
        agent: Any,
        decision: Any,
        services: AgentRuntimeServices,
        *,
        observed_step: int | None = None,
        approved_by_human: bool = False,
        observed_timeline_id: str | None = None,
        contributing_agents: tuple[str, ...] | None = None,
    ) -> bool:
        raise NotImplementedError

    def apply_agent_decisions(
        self,
        agent: Any,
        decision: Any,
        services: AgentRuntimeServices,
        *,
        observed_step: int | None = None,
        approved_by_human: bool = False,
        observed_timeline_id: str | None = None,
        contributing_agents: tuple[str, ...] | None = None,
    ) -> list[AgentDecision]:
        raise NotImplementedError

    def _execute_decision(
        self,
        agent: Any,
        decision: Any,
        services: AgentRuntimeServices,
        *,
        observed_step: int | None = None,
        contributing_agents: tuple[str, ...] = (),
    ) -> bool:
        raise NotImplementedError
