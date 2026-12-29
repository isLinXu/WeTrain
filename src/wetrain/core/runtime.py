from __future__ import annotations

__all__ = ["Runtime", "RuntimeResult", "RuntimeContext", "StepFn"]

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..governance import InterventionPolicy, InterventionTracker
from ..governance.mutation_handler import MutationHandler
from ..governance.rollback import PendingRollback, RollbackPolicy
from ..governance.rollback_guard import RollbackGuard
from ..governance.rsi_safety import RSISafetyGuard
from ..governance.supervisor import HumanSupervisor
from ..memory import ExperimentMemory
from ..memory.checkpoint import CheckpointManager
from ..memory.reporting import RunReport
from ..orchestration.agent_orchestrator import AgentOrchestrator
from ..orchestration.agent_shared import SharedAgentBus
from ..orchestration.async_agent import AsyncAgentConfig
from ..orchestration.coordination import RuntimeAgentCoordinator, RuntimeBlackboard
from .callback import CallbackList
from .events import EventLog
from .goal import Goal
from .graph import Graph
from .runtime_core import _RuntimeCore
from .runtime_fields import init_runtime_derived_fields
from .runtime_types import RuntimeContext as RuntimeContext
from .runtime_types import RuntimeResult, StepFn
from .state import StateHistoryConfig, TrainingState
from .training_loop import TrainingLoop


@dataclass
class Runtime(_RuntimeCore):
    step_fn: StepFn
    graph: Graph
    goal: Goal
    event_log: EventLog = field(default_factory=EventLog)
    experiment_name: str = "default-experiment"
    checkpoint_manager: CheckpointManager | None = None
    memory: ExperimentMemory | None = None
    supervisor: HumanSupervisor | None = None
    state: TrainingState = field(default_factory=TrainingState)
    report: RunReport | None = None
    backend: Any | None = None
    agent_plan: dict[str, Any] | None = None
    resumed: bool = False
    artifact_dir: Path | None = None
    intervention_policy: InterventionPolicy | None = None
    intervention_tracker: InterventionTracker = field(default_factory=InterventionTracker)
    async_agent_config: AsyncAgentConfig | None = None
    rollback_policy: RollbackPolicy | None = None
    rsi_safety_guard: RSISafetyGuard | None = None
    state_history_config: StateHistoryConfig = field(default_factory=StateHistoryConfig)
    pending_rollbacks: list[PendingRollback] = field(default_factory=list)
    agent_coordinator: RuntimeAgentCoordinator = field(default_factory=RuntimeAgentCoordinator)
    blackboard: RuntimeBlackboard = field(default_factory=RuntimeBlackboard)
    shared_bus: SharedAgentBus = field(default_factory=SharedAgentBus)
    callbacks: CallbackList = field(default_factory=CallbackList)
    agents: list[Any] = field(default_factory=list)
    _active_async_agent_worker: Any | None = field(default=None, init=False, repr=False)
    mutation_handler: MutationHandler = field(init=False, repr=False)
    rollback_guard: RollbackGuard = field(init=False, repr=False)
    agent_orchestrator: AgentOrchestrator = field(init=False, repr=False)

    def __post_init__(self) -> None:
        init_runtime_derived_fields(self)

    def run(self, agents: list[Any] | None = None) -> RuntimeResult:
        self._require_checkpoint_recovery()
        return TrainingLoop(self).run(agents)  # type: ignore[arg-type]
