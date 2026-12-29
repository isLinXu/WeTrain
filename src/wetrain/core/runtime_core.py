"""Shared runtime surface composed from checkpoint and artifact mixins."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..governance import InterventionPolicy, InterventionTracker
from ..governance.mutation_handler import MutationHandler
from ..governance.rollback import PendingRollback, RollbackPolicy
from ..governance.rollback_guard import RollbackGuard
from ..governance.runtime_mutation_provider import RuntimeMutationProvider
from ..governance.supervisor import HumanSupervisor
from ..memory import ExperimentMemory
from ..memory.checkpoint import CheckpointManager
from ..memory.reporting import RunReport
from ..memory.retrieval import ContextualMemoryRetriever
from ..orchestration.agent_orchestrator import AgentOrchestrator, AgentRuntimeServices
from ..orchestration.agent_shared import SharedAgentBus
from ..orchestration.async_agent import AsyncAgentConfig
from ..orchestration.coordination import RuntimeAgentCoordinator, RuntimeBlackboard
from ._runtime_artifacts import _RuntimeArtifactsMixin
from ._runtime_checkpoint import _LEGACY_GRAPH_STATE, _RuntimeCheckpointMixin
from .events import EventLog
from .goal import Goal
from .graph import Graph
from .state import TrainingState

__all__ = ["_LEGACY_GRAPH_STATE", "_RuntimeCore"]


class _RuntimeCore(_RuntimeCheckpointMixin, _RuntimeArtifactsMixin):
    """Shared runtime surface used by owned loops and external bridges."""

    # Fields declared in dataclass subclasses (Runtime, GenericTrainingBridge)
    mutation_handler: MutationHandler
    graph: Graph
    state: TrainingState
    backend: Any
    rollback_guard: RollbackGuard
    rollback_policy: RollbackPolicy | None
    pending_rollbacks: list[PendingRollback]
    agent_orchestrator: AgentOrchestrator
    agent_coordinator: RuntimeAgentCoordinator
    blackboard: RuntimeBlackboard
    shared_bus: SharedAgentBus
    supervisor: HumanSupervisor | None
    intervention_policy: InterventionPolicy | None
    intervention_tracker: InterventionTracker
    async_agent_config: AsyncAgentConfig | None
    experiment_name: str
    checkpoint_manager: CheckpointManager | None
    memory: ExperimentMemory | None
    goal: Goal
    event_log: EventLog
    report: RunReport | None
    artifact_dir: Path | None
    agent_plan: dict[str, Any] | None
    resumed: bool
    _best_value: Any
    _finished: bool
    _checkpoint_restore_error: str | None
    @property
    def mutations(self) -> MutationHandler:
        """Return the mutation handler, rebinding to current runtime state.

        C2 fix: previously this property silently mutated state on every access
        (calling bind() as a side effect). Now the bind is explicit and
        idempotent -- it only updates references, not logical state.
        """
        if self.mutation_handler.graph is not self.graph or self.mutation_handler.state is not self.state:
            self.mutation_handler.bind(self.graph, self.state, self.backend)
        return self.mutation_handler

    def active_rollback_guard(self) -> Any:
        """Return the rollback guard with current policy and pending items.

        W1 fix: previously this assigned self.pending_rollbacks directly to
        rollback_guard.pending, creating a shared reference. Mutations to
        one list (e.g. pending.clear() or pending[:]=remaining) would
        unexpectedly affect the other. Now we always sync the list reference
        so that rollback_guard.pending IS runtime.pending_rollbacks -- they
        share the same list object, and in-place mutations (clear, [:]=)
        correctly affect both.
        """
        self.rollback_guard.policy = self.rollback_policy
        # Keep the same list object so in-place mutations are visible
        # to both runtime.pending_rollbacks and rollback_guard.pending.
        self.pending_rollbacks = self.rollback_guard.pending
        return self.rollback_guard

    def active_agent_orchestrator(self) -> Any:
        self.agent_orchestrator.coordinator = self.agent_coordinator
        self.agent_orchestrator.blackboard = self.blackboard
        if getattr(self, "shared_bus", None) is not None:
            self.agent_orchestrator.shared_bus = self.shared_bus
        elif getattr(self.agent_orchestrator, "shared_bus", None) is not None:
            self.shared_bus = self.agent_orchestrator.shared_bus
        self.agent_orchestrator.supervisor = self.supervisor
        self.agent_orchestrator.intervention_policy = self.intervention_policy
        self.agent_orchestrator.intervention_tracker = self.intervention_tracker
        self.agent_orchestrator.async_config = getattr(self, "async_agent_config", None)
        return self.agent_orchestrator

    def agent_services(self) -> AgentRuntimeServices:
        orch = self.active_agent_orchestrator()
        capabilities = self.mutations.capabilities()
        if capabilities is not None:
            self.state.diagnostics["backend_capabilities"] = capabilities.to_dict()
            contract_issues = capabilities.contract_issues()
            if contract_issues:
                self.state.diagnostics["backend_contract_issues"] = contract_issues
            else:
                self.state.diagnostics.pop("backend_contract_issues", None)
        services = AgentRuntimeServices(
            graph=self.graph,
            state=self.state,
            goal=self.goal,
            event_log=self.event_log,
            mutations=RuntimeMutationProvider(self),
            mutation_handler=self.mutations,
            rollback_guard=self.active_rollback_guard(),
            learning_rate=self.learning_rate,
            memory_retriever=ContextualMemoryRetriever(self.memory) if self.memory is not None else None,
            shared=orch.shared_bus.as_readonly() if getattr(orch, "shared_bus", None) is not None else None,
        )
        transport = self._decision_transport()
        if transport is not None:
            services.decision_transport = transport
        return services

    def _decision_transport(self) -> Any:
        backend = getattr(self, "backend", None)
        if backend is not None and hasattr(backend, "decision_transport"):
            return backend.decision_transport()
        return None

    def set_learning_rate(self, value: float) -> None:
        self.mutations.set_learning_rate(value)

    def learning_rate(self) -> float | None:
        try:
            return self.mutations.learning_rate()
        except KeyError:
            return self.state.learning_rate

    def switch_optimizer(
        self,
        optimizer_name: str,
        *,
        learning_rate: float | None = None,
        **optimizer_kwargs: Any,
    ) -> str:
        return self.mutations.switch_optimizer(
            optimizer_name,
            learning_rate=learning_rate,
            **optimizer_kwargs,
        )

    def set_scheduler_gamma(self, gamma: float) -> float:
        return self.mutations.set_scheduler_gamma(gamma)


    def freeze_modules(self, module_names: list[str]) -> list[str]:
        return self.mutations.freeze_modules(module_names)

    def unfreeze_modules(self, module_names: list[str]) -> list[str]:
        return self.mutations.unfreeze_modules(module_names)

    def inject_adapters(self, module_names: list[str], rank: int = 2, alpha: float = 1.0) -> list[str]:
        return self.mutations.inject_adapters(module_names, rank=rank, alpha=alpha)

    def remove_adapters(self, module_names: list[str]) -> list[str]:
        return self.mutations.remove_adapters(module_names)

    def set_data_curriculum(self, *, difficulty_scale: float) -> float:
        return self.mutations.set_data_curriculum(difficulty_scale=difficulty_scale)

    def set_hard_sample_weight(self, weight: float) -> float:
        return self.mutations.set_hard_sample_weight(weight)
