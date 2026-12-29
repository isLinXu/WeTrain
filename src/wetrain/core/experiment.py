from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from ..agents import BaseAgent
from ..governance import InterventionPolicy
from ..governance._sandbox_clone import CloneFactories
from ..governance.capabilities import DataWeightsBinding, LearningRateBinding, NativeActionBinding, NativeControlBinding
from ..governance.rollback import RollbackPolicy
from ..governance.rsi_safety import RSISafetyGuard
from ..governance.sandbox import AgentSandbox, SandboxResult
from ..governance.supervisor import HumanSupervisor
from ..memory.checkpoint import ResumeConfig, build_checkpoint_manager, build_memory_storage
from ..memory.storage import StorageConfig
from ..ops.readiness import ProductionReadinessChecker, ProductionReadinessReport
from ..orchestration.async_agent import AsyncAgentConfig
from ..orchestration.coordination import CoordinationStrategy, RuntimeAgentCoordinator
from ..orchestration.planner import AgentPlanBundle, AgentPlanner
from .bridge import GenericTrainingBridge
from .callback import Callback, CallbackList
from .events import EventLog, EventLogConfig
from .goal import Goal
from .graph import Graph, GraphNode
from .runtime import Runtime, RuntimeResult, StepFn
from .state import StateHistoryConfig, TrainingState

if TYPE_CHECKING:
    from ..integrations.collectives import ForeignCollective


@dataclass
class Experiment:
    """Python-first builder for the WeTrain MVP."""

    name: str
    graph: Graph = field(default_factory=Graph)
    agents: list[BaseAgent] = field(default_factory=list)
    goal_config: Goal = field(default_factory=Goal)
    step_fn: StepFn | None = None
    artifact_dir: Path = field(default_factory=lambda: Path("artifacts"))
    enable_checkpoints: bool = True
    enable_memory: bool = True
    supervisor_policy: HumanSupervisor | None = None
    plan_bundle: AgentPlanBundle | None = None
    intervention_policy: InterventionPolicy | None = None
    async_agent_config: AsyncAgentConfig | None = None
    rollback_policy: RollbackPolicy | None = None
    rsi_safety_guard: RSISafetyGuard | None = None
    state_history_config: StateHistoryConfig = field(default_factory=StateHistoryConfig)
    event_log_config: EventLogConfig = field(default_factory=EventLogConfig)
    callback_list: CallbackList = field(default_factory=CallbackList)
    storage_config: StorageConfig | None = None
    resume_config: ResumeConfig | None = None
    agent_coordinator: RuntimeAgentCoordinator | None = None
    enforce_readiness: bool = False
    readiness_fail_on_error: bool = True

    def dataset(self, name: str, **config: Any) -> "Experiment":
        self.graph.add_node(GraphNode(name=name, kind="dataset", config=config))
        return self

    def model(self, name: str, **config: Any) -> "Experiment":
        self.graph.add_node(GraphNode(name=name, kind="model", config=config))
        return self

    def optimizer(self, name: str, **config: Any) -> "Experiment":
        self.graph.add_node(GraphNode(name="optimizer", kind="optimizer", config={"name": name, **config}))
        return self

    def metric(self, name: str, **config: Any) -> "Experiment":
        self.graph.add_node(GraphNode(name=name, kind="metric", config=config))
        return self

    def agent(
        self,
        agent: BaseAgent,
        *,
        adapt_policy: bool = False,
        policy_learning_rate: float = 0.05,
    ) -> "Experiment":
        if adapt_policy:
            from ..agents.policy import AgentPolicyAdapter

            AgentPolicyAdapter(agent, learning_rate=policy_learning_rate)
        self.agents.append(agent)
        self.graph.add_node(
            GraphNode(
                name=agent.name,
                kind="agent",
                config={"adapt_policy": adapt_policy} if adapt_policy else {},
            )
        )
        return self

    def goal(self, **config: Any) -> "Experiment":
        self.goal_config = Goal(**config)
        return self

    def coordination(
        self,
        coordinator: RuntimeAgentCoordinator | None = None,
        *,
        strategy: CoordinationStrategy | None = None,
        action_priorities: dict[str, float] | None = None,
        agent_priorities: dict[str, float] | None = None,
        resource_by_action: dict[str, str] | None = None,
    ) -> "Experiment":
        """Configure same-step multi-agent conflict arbitration.

        The configured coordinator is used by ``run()`` and ``bridge()``
        unless an explicit ``agent_coordinator`` argument overrides it.
        """
        if coordinator is not None:
            self.agent_coordinator = coordinator
        else:
            self.agent_coordinator = RuntimeAgentCoordinator(
                strategy=strategy,
                action_priorities=action_priorities,
                agent_priorities=agent_priorities,
                resource_by_action=resource_by_action,
            )
        return self

    def runtime(self, step_fn: StepFn) -> "Experiment":
        self.step_fn = step_fn
        return self

    def artifacts(self, path: str | Path) -> "Experiment":
        self.artifact_dir = Path(path)
        return self

    def supervisor(self, supervisor: HumanSupervisor) -> "Experiment":
        self.supervisor_policy = supervisor
        return self

    def interventions(self, policy: InterventionPolicy) -> "Experiment":
        self.intervention_policy = policy
        self.graph.add_node(GraphNode(name="intervention_policy", kind="intervention_policy", config=policy.to_dict()))
        return self

    def async_agents(
        self,
        enabled: bool = True,
        *,
        decision_interval: int = 1,
        max_pending_states: int = 1,
        max_pending_decisions: int = 64,
        drain_on_shutdown: bool = True,
        max_staleness: int | None = None,
    ) -> "Experiment":
        self.async_agent_config = AsyncAgentConfig(
            enabled=enabled,
            decision_interval=decision_interval,
            max_pending_states=max_pending_states,
            max_pending_decisions=max_pending_decisions,
            drain_on_shutdown=drain_on_shutdown,
            max_staleness=max_staleness,
        )
        self.graph.add_node(
            GraphNode(
                name="async_agents",
                kind="runtime_feature",
                config={
                    "enabled": enabled,
                    "decision_interval": decision_interval,
                    "max_pending_states": max_pending_states,
                    "max_pending_decisions": max_pending_decisions,
                    "drain_on_shutdown": drain_on_shutdown,
                    "max_staleness": max_staleness,
                },
            )
        )
        return self

    def rollback(
        self,
        enabled: bool = True,
        *,
        actions: set[str] | list[str] | tuple[str, ...] | None = None,
        monitor_metric: str | None = None,
        window_steps: int = 3,
        max_regression: float = 0.0,
        persist_watch: bool = False,
        magnitude_guard_factor: float | None = 10.0,
    ) -> "Experiment":
        """Configure intervention rollback watches.

        ``window_steps`` is safety-critical: the first review is a one-shot
        check at the deadline. Prefer leaving ``magnitude_guard_factor`` at its
        default (10x) so delayed order-of-magnitude collapses after the window
        still restore the pre-intervention snapshot. Pass
        ``magnitude_guard_factor=None`` for legacy clear-on-pass behaviour, or
        ``persist_watch=True`` to keep the full regression rule until the run ends.
        """
        action_set = set(actions) if actions is not None else {"adjust_learning_rate"}
        self.rollback_policy = RollbackPolicy(
            enabled=enabled,
            actions=action_set,
            monitor_metric=monitor_metric,
            window_steps=window_steps,
            max_regression=max_regression,
            persist_watch=persist_watch,
            magnitude_guard_factor=magnitude_guard_factor,
        )
        self.graph.add_node(
            GraphNode(
                name="rollback_policy",
                kind="rollback_policy",
                config=self.rollback_policy.to_dict(),
            )
        )
        return self

    def rsi_safety(
        self,
        enabled: bool = True,
        *,
        max_consecutive_improvements: int = 20,
        max_improvement_rate: float = 0.5,
        min_diversity: float = 0.1,
        diversity_window: int = 10,
        stagnation_window: int = 0,
        min_reward: float = 0.0,
    ) -> "Experiment":
        """Enable a latched safety stop for recursive self-improvement."""

        self.rsi_safety_guard = (
            RSISafetyGuard(
                max_consecutive_improvements=max_consecutive_improvements,
                max_improvement_rate=max_improvement_rate,
                min_diversity=min_diversity,
                diversity_window=diversity_window,
                stagnation_window=stagnation_window,
                min_reward=min_reward,
            )
            if enabled
            else None
        )
        self.graph.add_node(
            GraphNode(
                name="rsi_safety",
                kind="runtime_feature",
                config=(
                    {"enabled": False}
                    if self.rsi_safety_guard is None
                    else {"enabled": True, **self.rsi_safety_guard.to_dict()}
                ),
            )
        )
        return self

    def state_history(
        self,
        enabled: bool = True,
        *,
        layers: set[str] | list[str] | tuple[str, ...] | None = None,
        include_scalars: bool = True,
        max_points: int | None = None,
    ) -> "Experiment":
        layer_set = set(layers) if layers is not None else {
            "metrics",
            "optimization",
            "representation",
            "runtime",
            "data",
        }
        self.state_history_config = StateHistoryConfig(
            enabled=enabled,
            layers=layer_set,
            include_scalars=include_scalars,
            max_points=max_points,
        )
        self.graph.add_node(
            GraphNode(
                name="state_history",
                kind="state_history",
                config=self.state_history_config.to_dict(),
            )
        )
        return self

    def timeline(self, *, max_events: int | None = None) -> "Experiment":
        self.event_log_config = EventLogConfig(max_events=max_events)
        self.graph.add_node(
            GraphNode(
                name="timeline",
                kind="timeline",
                config=self.event_log_config.to_dict(),
            )
        )
        return self

    def callbacks(self, *callbacks: Callback) -> "Experiment":
        """Register passive lifecycle callbacks (logging, timing, export).

        Callbacks react read-only to lifecycle hooks (train start/end, step end,
        epoch end, goal reached, error) and never mutate training state. They
        complement agents, which actively decide and mutate.
        """
        for callback in callbacks:
            self.callback_list.append(callback)
        names = [getattr(cb, "name", cb.__class__.__name__) for cb in self.callback_list.callbacks]
        self.graph.add_node(
            GraphNode(
                name="callbacks",
                kind="callbacks",
                config={"callbacks": names},
            )
        )
        return self

    def track(
        self,
        *,
        wandb: dict[str, Any] | bool = False,
        swanlab: dict[str, Any] | bool = False,
        tensorboard: dict[str, Any] | bool = False,
        metrics: list[str] | None = None,
        interval: int = 1,
        log_system_metrics: bool = True,
        log_control_plane: bool = True,
    ) -> "Experiment":
        """Configure external metric tracking (WandB / SwanLab / TensorBoard).

        This is a convenience builder that creates a :class:`TrackerHub`,
        populates it with the requested trackers, and registers a
        :class:`TrackingCallback` on the experiment's callback list.

        Args:
            wandb: If ``True``, use default WandB settings. If a dict, passed
                as keyword arguments to :class:`WandBTracker`.
            swanlab: If ``True``, use default SwanLab settings. If a dict,
                passed as keyword arguments to :class:`SwanLabTracker`.
            tensorboard: If ``True``, use default TensorBoard settings. If a
                dict, passed as keyword arguments to :class:`TensorBoardTracker`.
            metrics: Metric names to track. ``None`` tracks all metrics present
                in :attr:`TrainingState.metrics` at each step.
            interval: Log every N steps.
            log_system_metrics: Whether to automatically log learning rate and
                epoch to a ``system/`` namespace.
            log_control_plane: Whether to log WeTrain control-plane telemetry
                (interventions, blocks, rollbacks, RSI state, goal progress)
                to a ``control/`` namespace plus end-of-run audit tables.

        Example::

            exp = Experiment("my-exp").track(
                wandb={"project": "my-project", "entity": "my-team"},
                swanlab={"project": "my-project"},
                metrics=["loss", "accuracy"],
                interval=10,
            )
        """
        from ..ops.tracking import (
            SwanLabTracker,
            TensorBoardTracker,
            TrackerHub,
            WandBTracker,
        )
        from .callback import TrackingCallback

        hub = TrackerHub()
        if wandb is True:
            hub.add(WandBTracker())
        elif isinstance(wandb, dict):
            hub.add(WandBTracker(**wandb))

        if swanlab is True:
            hub.add(SwanLabTracker())
        elif isinstance(swanlab, dict):
            hub.add(SwanLabTracker(**swanlab))

        if tensorboard is True:
            hub.add(TensorBoardTracker())
        elif isinstance(tensorboard, dict):
            hub.add(TensorBoardTracker(**tensorboard))

        self.callbacks(TrackingCallback(
            hub,
            metrics=metrics,
            interval=interval,
            log_system_metrics=log_system_metrics,
            log_control_plane=log_control_plane,
        ))
        return self

    def storage(self, config: StorageConfig) -> "Experiment":
        """Configure the storage backend for checkpoints and memory.

        Without this call, the experiment uses local filesystem (backward-
        compatible). With it, checkpoints and memory records are persisted
        through the configured backend (S3, GCS, in-memory, etc.).
        """
        self.storage_config = config
        self.graph.add_node(
            GraphNode(
                name="storage",
                kind="storage",
                config={"backend_type": config.backend_type, "bucket": config.bucket, "prefix": config.prefix},
            )
        )
        return self

    def resume(
        self,
        *,
        enabled: bool = True,
        from_step: int | None = None,
        prune_old: bool = True,
        keep_checkpoints: int = 3,
    ) -> "Experiment":
        """Configure automatic training resumption from the latest checkpoint.

        When enabled, ``run()`` will attempt to load the latest checkpoint
        and restore training state before continuing.
        """
        self.resume_config = ResumeConfig(
            enabled=enabled,
            from_step=from_step,
            prune_old=prune_old,
            keep_checkpoints=keep_checkpoints,
        )
        self.graph.add_node(
            GraphNode(
                name="resume",
                kind="resume",
                config={"enabled": enabled, "from_step": from_step, "keep_checkpoints": keep_checkpoints},
            )
        )
        return self

    def plan_agents(
        self,
        *,
        agent_coordinator: RuntimeAgentCoordinator | None = None,
    ) -> AgentPlanBundle:
        self.plan_bundle = AgentPlanner().build(
            self.agents,
            self.goal_config,
            self.graph,
            supervisor=self.supervisor_policy,
            runtime_coordinator=agent_coordinator,
        )
        self.graph.add_node(
            GraphNode(
                name="agent_plan",
                kind="agent_plan",
                config=self.plan_bundle.to_dict(),
            )
        )
        return self.plan_bundle

    def run(self, *, agent_coordinator: RuntimeAgentCoordinator | None = None) -> RuntimeResult:
        if self.step_fn is None:
            raise ValueError("Experiment.runtime(step_fn=...) must be configured before run().")
        self._run_readiness_gate()
        coordinator = agent_coordinator or self.agent_coordinator or RuntimeAgentCoordinator()
        plan_bundle = self.plan_agents(agent_coordinator=coordinator)
        experiment_dir = self.artifact_dir / self.name

        storage_backend = self.storage_config.create_backend() if self.storage_config is not None else None

        checkpoint_manager = None
        if self.enable_checkpoints:
            checkpoint_manager = build_checkpoint_manager(
                experiment_dir / "checkpoints",
                storage=storage_backend,
                storage_namespace=self.name if storage_backend is not None else "",
            )

        memory = build_memory_storage(
            experiment_dir / "memory" / "records.jsonl",
            storage=storage_backend,
            async_writes=storage_backend is None,
            storage_prefix=f"{self.name}/memory" if storage_backend is not None else None,
        )

        runtime = Runtime(
            step_fn=self.step_fn,
            graph=self.graph,
            goal=self.goal_config,
            agents=self.agents,
            event_log=EventLog(config=self.event_log_config),
            experiment_name=self.name,
            checkpoint_manager=checkpoint_manager,
            memory=memory,
            supervisor=self.supervisor_policy,
            agent_plan=plan_bundle.to_dict(),
            agent_coordinator=coordinator,
            artifact_dir=experiment_dir,
            intervention_policy=self.intervention_policy,
            async_agent_config=self.async_agent_config,
            rollback_policy=self.rollback_policy,
            rsi_safety_guard=self.rsi_safety_guard,
            state_history_config=self.state_history_config,
            callbacks=self.callback_list,
        )

        # Attempt resumption if configured
        if self.resume_config is not None and self.resume_config.enabled and checkpoint_manager is not None:
            resume_step = self.resume_config.latest_step_from(checkpoint_manager)
            if resume_step is not None:
                checkpoint_data = checkpoint_manager.load_step(resume_step)
                if checkpoint_data is not None:
                    self._restore_state(runtime, checkpoint_data)
                    if self.resume_config.prune_old:
                        checkpoint_manager.prune_keep_last(self.resume_config.keep_checkpoints)
                else:
                    raise ValueError(
                        f"Resume failed: checkpoint for step {resume_step} could not be loaded "
                        f"from {checkpoint_manager.directory}."
                    )

        return runtime.run(agents=self.agents)

    def readiness(self) -> ProductionReadinessReport:
        """Check whether this experiment is configured for production-style use."""

        return ProductionReadinessChecker().check_experiment(self)

    def readiness_gate(self, enabled: bool = True, *, fail_on_error: bool = True) -> "Experiment":
        """Enable or disable pre-flight readiness enforcement on run() and bridge()."""
        self.enforce_readiness = enabled
        self.readiness_fail_on_error = fail_on_error
        return self

    def _run_readiness_gate(self) -> ProductionReadinessReport | None:
        if not self.enforce_readiness:
            return None
        report = self.readiness()
        self.graph.add_node(
            GraphNode(
                name="readiness",
                kind="readiness",
                config=report.to_dict(),
            )
        )
        if self.readiness_fail_on_error and not report.ready:
            error_codes = ", ".join(issue.code for issue in report.issues if issue.severity == "error")
            raise ValueError(f"Readiness gate failed for {self.name!r}: {error_codes}")
        return report

    def bridge(
        self,
        *,
        backend: Any | None = None,
        cls: type | None = None,
        **bridge_kwargs: Any,
    ) -> GenericTrainingBridge:
        """Build a bridge for framework-owned training loops.

        Args:
            backend: Optional backend to attach to the bridge.
            cls: Bridge class to instantiate. Defaults to
                :class:`GenericTrainingBridge`. Use :class:`RLTrainingBridge`
                for RL-specific convenience methods.
            **bridge_kwargs: Additional keyword arguments passed to the bridge
                constructor (e.g. ``rl_metric_prefix`` for :class:`RLTrainingBridge`).
        """

        bridge_cls = cls if cls is not None else GenericTrainingBridge
        self._run_readiness_gate()
        agent_coordinator = bridge_kwargs.get("agent_coordinator")
        if agent_coordinator is None:
            agent_coordinator = self.agent_coordinator or RuntimeAgentCoordinator()
        elif not isinstance(agent_coordinator, RuntimeAgentCoordinator):
            raise TypeError("agent_coordinator must be a RuntimeAgentCoordinator")
        bridge_kwargs["agent_coordinator"] = agent_coordinator
        plan_bundle = self.plan_agents(agent_coordinator=agent_coordinator)
        experiment_dir = self.artifact_dir / self.name

        storage_backend = self.storage_config.create_backend() if self.storage_config is not None else None

        checkpoint_manager = None
        if self.enable_checkpoints:
            checkpoint_manager = build_checkpoint_manager(
                experiment_dir / "checkpoints",
                storage=storage_backend,
                storage_namespace=self.name if storage_backend is not None else "",
            )

        memory = build_memory_storage(
            experiment_dir / "memory" / "records.jsonl",
            storage=storage_backend,
            async_writes=storage_backend is None,
            storage_prefix=f"{self.name}/memory" if storage_backend is not None else None,
        )

        bridge = cast(
            GenericTrainingBridge,
            bridge_cls(
                experiment_name=self.name,
                graph=self.graph,
                goal=self.goal_config,
                agents=self.agents,
                event_log=EventLog(config=self.event_log_config),
                checkpoint_manager=checkpoint_manager,
                memory=memory,
                supervisor=self.supervisor_policy,
                agent_plan=plan_bundle.to_dict(),
                artifact_dir=experiment_dir,
                intervention_policy=self.intervention_policy,
                rollback_policy=self.rollback_policy,
                rsi_safety_guard=self.rsi_safety_guard,
                async_agent_config=bridge_kwargs.pop("async_agent_config", self.async_agent_config),
                state_history_config=self.state_history_config,
                callbacks=self.callback_list,
                backend=backend,
                **bridge_kwargs,
            ),
        )

        # Optional automatic restore for framework-owned loops. The outer loop
        # still owns stepping; WeTrain only restores state/graph/weights once.
        if self.resume_config is not None and self.resume_config.enabled and checkpoint_manager is not None:
            resume_step = self.resume_config.latest_step_from(checkpoint_manager)
            if resume_step is not None:
                checkpoint_data = checkpoint_manager.load_step(resume_step)
                if checkpoint_data is None:
                    raise ValueError(
                        f"Resume failed: checkpoint for step {resume_step} could not be loaded "
                        f"from {checkpoint_manager.directory}."
                    )
                restored = bridge.restore_from_payload(checkpoint_data)
                if not restored:
                    raise ValueError("Resume failed: checkpoint payload has no 'state' section.")
                if self.resume_config.prune_old:
                    checkpoint_manager.prune_keep_last(self.resume_config.keep_checkpoints)

        return bridge

    def foreign_adapter(
        self,
        *,
        optimizer: Any | None = None,
        learning_rate_binding: LearningRateBinding | None = None,
        control_bindings: dict[str, NativeControlBinding | DataWeightsBinding | NativeActionBinding] | None = None,
        apply_learning_rate: bool = True,
        capability_name: str = "foreign",
        distributed_metric_reducer: Callable[[Sequence[Mapping[str, Any]]], Mapping[str, Any]] | None = None,
        distributed_metric_reducer_id: str | None = None,
        distributed_collective: ForeignCollective | None = None,
        backend: Any | None = None,
        **bridge_kwargs: Any,
    ) -> Any:
        """Build a :class:`~wetrain.integrations.ForeignTrainerAdapter` over ``bridge()``.

        Convenience for framework-owned loops that want observation and bound native controls.
        ``capability_name`` labels diagnostics; it does not grant additional write authority.
        ``distributed_collective`` can coordinate WeTrain state through a non-Torch
        framework process group; it does not synchronize model training itself.
        """
        from ..integrations import ForeignTrainerAdapter

        return ForeignTrainerAdapter(
            bridge=self.bridge(backend=backend, **bridge_kwargs),
            optimizer=optimizer,
            learning_rate_binding=learning_rate_binding,
            control_bindings=control_bindings or {},
            apply_learning_rate=apply_learning_rate,
            capability_name=capability_name,
            distributed_metric_reducer=distributed_metric_reducer,
            distributed_metric_reducer_id=distributed_metric_reducer_id,
            distributed_collective=distributed_collective,
        )

    def run_sandbox(self, states: list[dict[str, Any]], *, clone_factories: CloneFactories | None = None) -> SandboxResult:
        sandbox = AgentSandbox(
            graph=self.graph,
            goal=self.goal_config,
            agents=self.agents,
            supervisor=self.supervisor_policy,
            intervention_policy=self.intervention_policy,
            clone_factories=clone_factories,
        )
        return sandbox.run(cast(list[TrainingState | dict[str, Any]], states))

    @staticmethod
    def _restore_state(runtime: Runtime, checkpoint_data: dict[str, Any]) -> None:
        """Restore runtime state and graph from a checkpoint payload.

        Delegates to ``Runtime.restore_from_payload`` so the resume path and
        ``restore_latest_checkpoint`` share one implementation. The old body
        read flat top-level keys while checkpoints store data under
        ``["state"]``/``["graph"]``, so nothing was actually restored.
        """
        restored = runtime.restore_from_payload(checkpoint_data)
        if not restored:
            raise ValueError("Resume failed: checkpoint payload has no 'state' section.")
