from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from ..governance.mutation_handler import MutationHandler
from ..governance.rollback_guard import RollbackGuard
from ..memory.reporting import RunReport
from ..orchestration.agent_orchestrator import AgentOrchestrator, AgentRuntimeServices
from .events import EventLog
from .goal import Goal
from .graph import Graph
from .state import TrainingState


@dataclass
class RuntimeContext:
    graph: Graph
    state: TrainingState
    runtime: Any


@dataclass
class RuntimeResult:
    state: TrainingState
    graph: Graph
    events: EventLog
    report: RunReport | None = None
    agent_plan: dict[str, Any] | None = None


StepFn = Callable[[RuntimeContext], dict[str, Any]]


@runtime_checkable
class TrainingLoopRuntime(Protocol):
    """Runtime surface consumed by TrainingLoop."""

    step_fn: StepFn
    graph: Graph
    goal: Goal
    event_log: EventLog
    agent_plan: dict[str, Any] | None
    state: TrainingState
    state_history_config: Any
    backend: Any | None
    checkpoint_manager: Any | None
    async_agent_config: Any | None
    agents: list[Any]
    _active_async_agent_worker: Any | None
    resumed: bool
    mutations: MutationHandler

    def _require_checkpoint_recovery(self) -> None: ...

    def learning_rate(self) -> float | None: ...

    def save_checkpoint(self) -> Any: ...

    def finish_result(self) -> RuntimeResult: ...

    def active_agent_orchestrator(self) -> AgentOrchestrator: ...

    def active_rollback_guard(self) -> RollbackGuard: ...

    def agent_services(self) -> AgentRuntimeServices: ...
