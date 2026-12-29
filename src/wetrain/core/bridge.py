from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..governance import InterventionPolicy, InterventionTracker
from ..governance.mutation_handler import MutationHandler, MutationResult
from ..governance.rollback import PendingRollback, RollbackPolicy
from ..governance.rollback_guard import RollbackGuard
from ..governance.rsi_safety import RSISafetyGuard
from ..governance.step_validation import validate_step_index
from ..governance.supervisor import HumanSupervisor
from ..memory import ExperimentMemory
from ..memory.checkpoint import CheckpointManager
from ..memory.reporting import RunReport
from ..orchestration.agent_orchestrator import AgentOrchestrator
from ..orchestration.agent_shared import SharedAgentBus
from ..orchestration.async_agent import AsyncAgentConfig, AsyncAgentWorker
from ..orchestration.coordination import RuntimeAgentCoordinator, RuntimeBlackboard
from .callback import CallbackContext, CallbackHook, CallbackList
from .events import Event, EventLog
from .goal import Goal, _finite_metric_value
from .graph import Graph
from .runtime_core import _RuntimeCore
from .runtime_fields import init_runtime_derived_fields
from .runtime_types import RuntimeResult
from .state import StateHistoryConfig, TrainingState

TERMINAL_STATUSES = {"goal_reached", "max_steps_reached", "failed", "stopped", "stopped_by_operator"}


@dataclass(slots=True)
class BridgeStepResult:
    """Result returned after an external training loop reports one step."""

    state: TrainingState
    graph: Graph
    events: list[Event]
    primary_metric: float | None
    goal_reached: bool
    max_steps_reached: bool
    should_stop: bool
    last_mutation: MutationResult | None = None
    mutations: list[MutationResult] = field(default_factory=list)


@dataclass
class GenericTrainingBridge(_RuntimeCore):
    """Embed WeTrain agents into a training loop owned by another framework.

    The bridge is synchronous by design: the external loop calls ``observe_step``
    after it has completed a framework-owned train step, then decides whether to
    stop based on the returned ``BridgeStepResult``.
    """

    experiment_name: str
    graph: Graph
    goal: Goal
    agents: list[Any] = field(default_factory=list)
    event_log: EventLog = field(default_factory=EventLog)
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
    rollback_policy: RollbackPolicy | None = None
    rsi_safety_guard: RSISafetyGuard | None = None
    async_agent_config: AsyncAgentConfig | None = None
    state_history_config: StateHistoryConfig = field(default_factory=StateHistoryConfig)
    pending_rollbacks: list[PendingRollback] = field(default_factory=list)
    agent_coordinator: RuntimeAgentCoordinator = field(default_factory=RuntimeAgentCoordinator)
    blackboard: RuntimeBlackboard = field(default_factory=RuntimeBlackboard)
    shared_bus: SharedAgentBus = field(default_factory=SharedAgentBus)
    callbacks: CallbackList = field(default_factory=CallbackList)
    mutation_handler: MutationHandler = field(init=False, repr=False)
    rollback_guard: RollbackGuard = field(init=False, repr=False)
    agent_orchestrator: AgentOrchestrator = field(init=False, repr=False)
    _active_async_agent_worker: AsyncAgentWorker | None = field(default=None, init=False, repr=False)
    _best_value: float | None = field(default=None, init=False, repr=False)
    _started: bool = field(default=False, init=False, repr=False)
    _finished: bool = field(default=False, init=False, repr=False)
    _last_epoch: int = field(default=-1, init=False, repr=False)
    _epoch_explicitly_set: bool = field(default=False, init=False, repr=False)

    def __post_init__(self) -> None:
        init_runtime_derived_fields(self)
        self.state.history_config = self.state_history_config
        self._best_value = _finite_metric_value(self.state.best_metric)
        self.state.best_metric = self._best_value
        if self.state.learning_rate is None:
            self.state.learning_rate = self.learning_rate()

    def observe_step(
        self,
        outputs: Mapping[str, Any] | None = None,
        *,
        step: int | None = None,
        epoch: int | None = None,
        metrics: Mapping[str, Any] | None = None,
        optimization: Mapping[str, Any] | None = None,
        representation: Mapping[str, Any] | None = None,
        runtime: Mapping[str, Any] | None = None,
        data: Mapping[str, Any] | None = None,
        diagnostics: Mapping[str, Any] | None = None,
        status: str | None = "running",
        agents: list[Any] | None = None,
        run_agents: bool = True,
        save_checkpoint: bool = True,
    ) -> BridgeStepResult:
        """Report one externally executed train step to WeTrain."""

        normalized_step = validate_step_index(step) if step is not None else None
        self._require_checkpoint_recovery()
        self._ensure_started()
        before_event_ids = {id(event) for event in self.event_log.events}
        before_mutation_id = id(self.mutation_handler.last_result)
        self.mutation_handler.results.clear()

        if step is None:
            self.state.step += 1
        else:
            assert normalized_step is not None
            next_step = normalized_step
            if next_step < self.state.step:
                self.state.advance_timeline()
            self.state.step = next_step
        if epoch is not None:
            self.state.epoch = int(epoch)
            self._epoch_explicitly_set = True
        if status is not None and self.state.status not in TERMINAL_STATUSES:
            self.state.status = status
        elif self.state.status == "initialized":
            self.state.status = "running"

        self.state.learning_rate = self.learning_rate()
        self._update_state_layers(
            outputs=outputs,
            metrics=metrics,
            optimization=optimization,
            representation=representation,
            runtime=runtime,
            data=data,
            diagnostics=diagnostics,
        )
        self._sync_observed_learning_rate()
        primary = self._primary_metric()
        self._track_best_metric(primary)
        self.state.goal_progress = self.goal.progress(primary, self.state.best_metric)
        self.state.record_history(self.state.step)
        self._emit_step(primary)

        if agents is not None:
            if agents is not self.agents and self._active_async_agent_worker is not None:
                self._stop_async_worker(wait=False)
            self.agents = agents
        selected_agents = self.agents
        if run_agents and self.state.status not in TERMINAL_STATUSES:
            async_worker = self._ensure_async_worker(selected_agents)
            if async_worker is not None:
                orchestrator = self.active_agent_orchestrator()
                orchestrator.drain_async_agent_worker(async_worker, self.agent_services())
                will_continue = (
                    not (primary is not None and self.goal.reached(primary))
                    and self.state.step < self.goal.max_steps
                    and self.state.status not in TERMINAL_STATUSES
                )
                if will_continue:
                    orchestrator.submit_async_agent_state(
                        async_worker,
                        self.agent_services(),
                        self.state.step,
                    )
            else:
                self.active_agent_orchestrator().handle_agents_coordinated(selected_agents, self.agent_services())
            self.active_rollback_guard().review(
                self.graph,
                self.state,
                self.goal,
                self.mutations,
                self.event_log,
            )

        self._fire_callbacks(CallbackHook.STEP_END, step=self.state.step)
        self._maybe_fire_epoch_end()

        goal_reached = (primary is not None and self.goal.reached(primary)
                        and not self.state.diagnostics.get("mutation_recovery_required"))
        max_steps_reached = self.state.step >= self.goal.max_steps
        if goal_reached and self.state.status == "running":
            self.state.status = "goal_reached"
            self._fire_callbacks(CallbackHook.GOAL_REACHED, step=self.state.step)
            self.event_log.emit(
                "runtime",
                "goal reached; external training loop should stop",
                step=self.state.step,
                metric=self.goal.primary_metric,
                value=primary,
            )
        elif max_steps_reached and self.state.status == "running":
            self.state.status = "max_steps_reached"
            self.event_log.emit(
                "runtime",
                "max steps reached; external training loop should stop",
                step=self.state.step,
            )

        if save_checkpoint and not self.state.diagnostics.get("mutation_recovery_required"):
            self.save_checkpoint()
        new_events = [event for event in self.event_log.events if id(event) not in before_event_ids]
        last_mutation = self.mutation_handler.last_result
        if id(last_mutation) == before_mutation_id:
            last_mutation = None
        return BridgeStepResult(
            state=self.state,
            graph=self.graph,
            events=new_events,
            primary_metric=primary,
            goal_reached=goal_reached,
            max_steps_reached=max_steps_reached,
            should_stop=goal_reached or max_steps_reached or self.state.status in TERMINAL_STATUSES | {"error"},
            last_mutation=last_mutation,
            mutations=list(self.mutation_handler.results),
        )

    def observe_error(
        self,
        exc: BaseException,
        *,
        step: int | None = None,
        can_recover: bool | None = None,
        agents: list[Any] | None = None,
    ) -> bool:
        """Report an external step failure and let recovery agents respond."""

        normalized_step = validate_step_index(step) if step is not None else None
        self._ensure_started()
        if step is not None:
            assert normalized_step is not None
            next_step = normalized_step
            if next_step < self.state.step:
                self.state.advance_timeline()
            self.state.step = next_step
        terminal = self._finished or self.state.status in TERMINAL_STATUSES
        if not terminal:
            self.state.status = "error"
        self.state.diagnostics["exception"] = repr(exc)
        self.state.diagnostics["can_recover"] = (
            False if terminal else self.checkpoint_manager is not None if can_recover is None else can_recover
        )
        self.event_log.emit(
            "runtime_error",
            "external training step raised an exception",
            step=self.state.step,
            exception=repr(exc),
        )
        self._fire_callbacks(CallbackHook.ERROR, step=self.state.step)
        # Late error telemetry is not permission to resume a stopped run.
        # Keep reporting it, but do not invoke automatic recovery agents.
        if terminal:
            return False
        if self._active_async_agent_worker is not None:
            self._stop_async_worker(wait=False)
        selected_agents = self.agents if agents is None else agents
        self.active_agent_orchestrator().handle_agents_coordinated(selected_agents, self.agent_services())
        recovered = self.state.status == "running"
        if recovered:
            self.event_log.emit(
                "runtime_recovered",
                "runtime restored from latest checkpoint",
                step=self.state.step,
            )
        return recovered

    def finish(
        self,
        *,
        status: str | None = None,
        agents: list[Any] | None = None,
        run_agents: bool = True,
    ) -> RuntimeResult:
        """Finish the bridge run, run terminal agents, and flush artifacts."""

        try:
            self._require_checkpoint_recovery()
        except RuntimeError:
            status = "failed"
        if status is not None:
            self.state.status = status
        elif self.state.status not in TERMINAL_STATUSES:
            self.state.status = "max_steps_reached"

        if not self._finished:
            selected_agents = self.agents if agents is None else agents
            worker = self._active_async_agent_worker
            if worker is not None:
                cfg = self.async_agent_config
                worker.stop(wait=cfg.drain_on_shutdown if cfg is not None else True)
                if run_agents:
                    self.active_agent_orchestrator().drain_async_agent_worker(worker, self.agent_services())
                if worker.checkpoint_safe():
                    self._active_async_agent_worker = None
            elif run_agents:
                self.active_agent_orchestrator().handle_agents_coordinated(selected_agents, self.agent_services())
            if self.state.diagnostics.get("mutation_recovery_required"):
                self.state.status = "failed"
            self.event_log.emit(
                "runtime",
                "external training bridge finished",
                step=self.state.step,
                status=self.state.status,
            )
            self._fire_callbacks(CallbackHook.TRAIN_END, step=self.state.step)
        return self.finish_result()

    def close_async_agents(self, *, wait: bool = True) -> None:
        """Stop any running background async agent worker."""

        self._stop_async_worker(wait=wait)

    def async_agent_stats(self) -> dict[str, Any] | None:
        """Return backpressure statistics from the active async agent worker, if any."""

        worker = self._active_async_agent_worker
        if worker is None:
            return None
        return worker.stats().to_dict()

    def _ensure_async_worker(self, agents: list[Any]) -> AsyncAgentWorker | None:
        cfg = self.async_agent_config
        if cfg is None or not cfg.enabled or not agents:
            return None
        if self._active_async_agent_worker is None:
            self._active_async_agent_worker = self.active_agent_orchestrator().start_async_agent_worker(agents)
        return self._active_async_agent_worker

    def _stop_async_worker(self, *, wait: bool) -> None:
        worker = self._active_async_agent_worker
        if worker is None:
            return
        worker.stop(wait=wait)
        if worker.checkpoint_safe():
            self._active_async_agent_worker = None

    def _ensure_started(self) -> None:
        if self._started:
            return
        self._apply_backend_capabilities()
        if self.agent_plan is not None:
            self.event_log.emit("agent_plan", "agent plan prepared", step=self.state.step, plan=self.agent_plan)
        self.event_log.emit("runtime", "external training bridge started", step=self.state.step, graph=self.graph.snapshot())
        self._fire_callbacks(CallbackHook.TRAIN_START, step=self.state.step)
        self._started = True

    def _apply_backend_capabilities(self) -> None:
        if self.backend is None or not hasattr(self.backend, "runtime_capabilities"):
            return
        capabilities = self.backend.runtime_capabilities()
        self.state.runtime.update(
            {
                "amp_enabled": float(bool(capabilities.get("amp_enabled", False))),
                "compile_enabled": float(bool(capabilities.get("compile_enabled", False))),
                "amp_requested": float(bool(capabilities.get("amp_requested", False))),
                "compile_requested": float(bool(capabilities.get("compile_requested", False))),
                "distributed_requested": float(bool(capabilities.get("distributed_requested", False))),
                "distributed_supported": float(bool(capabilities.get("distributed_supported", False))),
                "world_size": float(capabilities.get("world_size", 1)),
                "rank": float(capabilities.get("rank", 0)),
            }
        )
        self.state.diagnostics.update(capabilities)
        if capabilities.get("distributed_requested", False) and not capabilities.get("distributed_supported", False):
            reason = getattr(self.backend, "_distributed_fallback_reason", None)
            self.state.diagnostics["execution_warning"] = (
                str(reason)
                if reason
                else "distributed execution requested but not activated in this runtime"
            )

    def _update_state_layers(
        self,
        *,
        outputs: Mapping[str, Any] | None,
        metrics: Mapping[str, Any] | None,
        optimization: Mapping[str, Any] | None,
        representation: Mapping[str, Any] | None,
        runtime: Mapping[str, Any] | None,
        data: Mapping[str, Any] | None,
        diagnostics: Mapping[str, Any] | None,
    ) -> None:
        metric_values = self._layer_values(outputs, "metrics", metrics)
        self.state.metrics.update(metric_values)
        self.state.updated_metrics = frozenset(metric_values.keys())
        self.state.optimization.update(self._layer_values(outputs, "optimization", optimization))
        self.state.representation.update(self._layer_values(outputs, "representation", representation))
        self.state.runtime.update(self._layer_values(outputs, "runtime", runtime))
        # These fields describe this observation's measured work, not
        # persistent run configuration. A missing declaration on a step must
        # not inherit the previous step's count, unit or scope.
        self.state.data.pop("work_units", None)
        self.state.data.pop("work_unit_name", None)
        self.state.data.pop("work_unit_scope", None)
        self.state.data.update(self._layer_values(outputs, "data", data))
        self.state.diagnostics.update(self._layer_values(outputs, "diagnostics", diagnostics))

    def _layer_values(
        self,
        outputs: Mapping[str, Any] | None,
        layer_name: str,
        explicit: Mapping[str, Any] | None,
    ) -> dict[str, Any]:
        values: dict[str, Any] = {}
        if outputs is not None and outputs.get(layer_name) is not None:
            raw = outputs[layer_name]
            if not isinstance(raw, Mapping):
                raise TypeError(f"outputs['{layer_name}'] must be a mapping.")
            values.update(raw)
        if explicit is not None:
            values.update(explicit)
        return values

    def _primary_metric(self) -> float | None:
        return _finite_metric_value(self.state.metric(self.goal.primary_metric))

    def _sync_observed_learning_rate(self) -> None:
        value = self.state.optimization.get("learning_rate")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return
        self.state.learning_rate = float(value)
        if "optimizer" in self.graph.nodes:
            self.graph.mutate_node("optimizer", learning_rate=float(value))

    def _track_best_metric(self, primary: float | None) -> None:
        primary = _finite_metric_value(primary)
        if primary is None:
            return
        is_better = (
            self._best_value is None
            or (self.goal.direction == "min" and primary < self._best_value)
            or (self.goal.direction == "max" and primary > self._best_value)
        )
        if is_better:
            self._best_value = primary
            self.state.best_metric = primary

    def _emit_step(self, primary: float | None) -> None:
        observation_kind = self.state.diagnostics.get("observation_kind")
        description = "evaluation" if observation_kind == "evaluation" else "training step"
        self.event_log.emit(
            "step",
            f"observed external {description} with {self.goal.primary_metric}={primary}",
            step=self.state.step,
            metrics=dict(self.state.metrics),
            optimization=dict(self.state.optimization),
            representation=dict(self.state.representation),
            runtime=dict(self.state.runtime),
            data=dict(self.state.data),
            diagnostics=dict(self.state.diagnostics),
        )

    def _maybe_fire_epoch_end(self) -> None:
        """Fire ``EPOCH_END`` when the externally reported epoch advances.

        The bridge does not own the step loop, so epoch boundaries are driven by
        the value the framework passes to ``observe_step(epoch=...)``. We fire
        once per newly observed epoch index.

        If no ``epoch`` argument was ever passed, the callback will NOT fire —
        epoch events should only fire when the external framework explicitly
        reports epoch boundaries.
        """
        if not self._epoch_explicitly_set:
            return
        current_epoch = int(self.state.epoch)
        if current_epoch <= self._last_epoch:
            return
        self._last_epoch = current_epoch
        self.event_log.emit(
            "epoch",
            "epoch boundary reached",
            step=self.state.step,
            epoch=current_epoch,
        )
        self._fire_callbacks(CallbackHook.EPOCH_END, step=self.state.step)

    def _fire_callbacks(self, hook: CallbackHook, *, step: int) -> None:
        if len(self.callbacks) == 0:
            return
        ctx = CallbackContext(
            state=self.state,
            graph=self.graph,
            event_log=self.event_log,
            step=step,
            hook=hook,
        )
        self.callbacks.fire(hook, ctx)
