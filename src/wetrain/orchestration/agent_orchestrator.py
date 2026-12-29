"""Agent orchestration — composed from focused phase mixins.

``AgentOrchestrator`` coordinates agent decisions, approvals, application, and
async outcomes. The implementation is decomposed across:

- ``orchestrator_base``: :class:`AgentRuntimeServices`, :class:`OrchestratorContext`
  (attribute contract + shared helpers)
- ``orchestrator_decide``: :class:`DecideMixin` (decision gathering, coordination,
  distributed broadcast, async outcomes)
- ``orchestrator_apply``: :class:`ApplyMixin` (governance review + execution +
  rollback tracking)
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..governance import InterventionPolicy, InterventionTracker
from ..governance.supervisor import HumanSupervisor
from .agent_shared import SharedAgentBus
from .async_agent import AsyncAgentConfig
from .coordination import RuntimeAgentCoordinator, RuntimeBlackboard
from .orchestrator_apply import ApplyMixin
from .orchestrator_base import AgentRuntimeServices, OrchestratorContext
from .orchestrator_decide import DecideMixin

__all__ = ["AgentOrchestrator", "AgentRuntimeServices", "OrchestratorContext"]


@dataclass
class AgentOrchestrator(DecideMixin, ApplyMixin, OrchestratorContext):
    """Coordinate agent decisions, approvals, application, and async outcomes."""

    coordinator: RuntimeAgentCoordinator = field(default_factory=RuntimeAgentCoordinator)
    blackboard: RuntimeBlackboard = field(default_factory=RuntimeBlackboard)
    shared_bus: SharedAgentBus = field(default_factory=SharedAgentBus)
    supervisor: HumanSupervisor | None = None
    intervention_policy: InterventionPolicy | None = None
    intervention_tracker: InterventionTracker = field(default_factory=InterventionTracker)
    async_config: AsyncAgentConfig | None = None
