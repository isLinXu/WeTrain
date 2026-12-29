"""Memory persistence, replay, audit, manifest, and finish mixin for :class:`_RuntimeCore`."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..governance import InterventionPolicy, InterventionTracker
from ..governance.mutation_handler import MutationHandler
from ..governance.rollback import PendingRollback, RollbackPolicy
from ..governance.rollback_guard import RollbackGuard
from ..governance.supervisor import HumanSupervisor
from ..memory import ExperimentMemory, MemoryRecord
from ..memory.checkpoint import CheckpointManager
from ..memory.replay import ReplayEngine
from ..memory.reporting import RunReport
from ..memory.task_profile import TaskProfile
from ..orchestration.agent_orchestrator import AgentOrchestrator
from ..orchestration.agent_shared import SharedAgentBus
from ..orchestration.async_agent import AsyncAgentConfig
from ..orchestration.coordination import RuntimeAgentCoordinator, RuntimeBlackboard
from .events import EventLog
from .goal import Goal
from .graph import Graph, GraphNode
from .runtime_types import RuntimeResult
from .state import TrainingState


class _RuntimeArtifactsMixin:
    """Memory records, governance audit, artifact manifests, and run finalization."""

    if TYPE_CHECKING:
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
        def mutations(self) -> MutationHandler: ...
        def active_rollback_guard(self) -> RollbackGuard: ...
        def active_agent_orchestrator(self) -> AgentOrchestrator: ...
        def learning_rate(self) -> float | None: ...
        def snapshot(self) -> dict[str, Any]: ...
        def save_checkpoint(self) -> Path | str | None: ...
        def _require_checkpoint_recovery(self) -> None: ...

    def _capture_policy_knobs(self) -> None:
        knobs: dict[str, Any] = {}
        updates: dict[str, Any] = {}
        for agent in getattr(self, "agents", []) or []:
            adapter = getattr(agent, "_policy_adapter", None)
            if adapter is not None:
                try:
                    agent_name = str(getattr(agent, "name", agent.__class__.__name__))
                    agent_knobs = adapter.snapshot_knobs()
                    if agent_knobs:
                        knobs[agent_name] = dict(agent_knobs)
                    updates[agent_name] = list(getattr(adapter, "updates", []))
                except Exception:  # noqa: BLE001
                    continue
        if knobs:
            self.state.diagnostics["policy_knobs"] = knobs
            self.state.diagnostics["policy_updates"] = updates

    def persist_memory(self) -> None:
        if self.memory is None:
            return
        self._capture_policy_knobs()
        capability_profile = self.state.diagnostics.get("backend_capabilities")
        backend_name = None
        if isinstance(capability_profile, Mapping):
            candidate = capability_profile.get("name")
            if isinstance(candidate, str) and candidate and candidate != "foreign":
                backend_name = candidate
        self.memory.append(
            MemoryRecord(
                experiment=self.experiment_name,
                step=self.state.step,
                metrics=dict(self.state.metrics),
                optimization=dict(self.state.optimization),
                representation=dict(self.state.representation),
                runtime=dict(self.state.runtime),
                data=dict(self.state.data),
                diagnostics=dict(self.state.diagnostics),
                graph=self.graph.snapshot(),
                tags={
                    "status": self.state.status,
                    "timeline_id": self.state.timeline_id,
                    "task_profile": TaskProfile.from_graph_and_goal(
                        self.graph,
                        self.goal,
                        backend_name=backend_name,
                    ).to_dict(),
                },
            )
        )

    def replay(self) -> ReplayEngine:
        return ReplayEngine(checkpoint_manager=self.checkpoint_manager, memory=self.memory)

    def governance_audit(self) -> dict[str, Any]:
        """Summarize governance enforcement, blocks, rollbacks, and conflicts."""
        events = list(self.event_log.events)
        blocked_interventions = [ev for ev in events if ev.kind == "intervention_blocked"]
        supervisor_rejections = [ev for ev in events if ev.kind == "review_blocked"]
        rsi_blocks = [ev for ev in events if ev.kind == "rsi_mutation_blocked"]
        rollbacks = [ev for ev in events if ev.kind == "rollback"]
        blocked_reasons: list[str] = []
        for ev in (*blocked_interventions, *supervisor_rejections, *rsi_blocks):
            reason = ev.payload.get("reason")
            if isinstance(reason, str) and reason and reason not in blocked_reasons:
                blocked_reasons.append(reason)
        return {
            "policy_configured": self.intervention_policy is not None,
            "supervisor_configured": self.supervisor is not None,
            "rollback_configured": bool(getattr(self.rollback_policy, "enabled", False)),
            "executed_actions": sum(self.intervention_tracker.counts.values()),
            "action_counts": dict(self.intervention_tracker.counts),
            "blocked_interventions": len(blocked_interventions),
            "supervisor_rejections": len(supervisor_rejections),
            "rsi_blocks": len(rsi_blocks),
            "rollbacks": len(rollbacks),
            "conflicts": len(self.blackboard.conflicts),
            "blocked_reasons": blocked_reasons[:10],
        }

    def artifact_manifest(self) -> dict[str, Any]:
        checkpoint_dir = self.checkpoint_manager.directory if self.checkpoint_manager is not None else None
        latest_checkpoint = self.checkpoint_manager.latest_path() if self.checkpoint_manager is not None else None
        memory_path = self.memory.path if self.memory is not None else None
        memory_records = len(self.memory.records()) if self.memory is not None else 0
        return {
            "experiment": self.experiment_name,
            "status": self.state.status,
            "step": self.state.step,
            "goal": asdict(self.goal),
            "primary_metric": self.goal.primary_metric,
            "final_metric": self.state.metric(self.goal.primary_metric),
            "best_metric": self.state.best_metric,
            "metrics": dict(self.state.metrics),
            "learning_rate": self.state.learning_rate,
            "event_count": len(self.event_log.events),
            "event_log": self.event_log.stats(),
            "graph_node_count": len(self.graph.nodes),
            "interventions": self.intervention_tracker.to_dict(),
            "runtime_coordination": self.blackboard.to_dict(),
            "governance_audit": self.governance_audit(),
            "artifacts": {
                "root": str(self.artifact_dir) if self.artifact_dir is not None else None,
                "checkpoint_dir": str(checkpoint_dir) if checkpoint_dir is not None else None,
                "latest_checkpoint": str(latest_checkpoint) if latest_checkpoint is not None else None,
                "memory_path": str(memory_path) if memory_path is not None else None,
                "memory_records": memory_records,
                "report": asdict(self.report) if self.report is not None else None,
            },
            "agent_plan": self.agent_plan,
        }

    def save_manifest(self) -> Path | None:
        if self.artifact_dir is None:
            return None
        self.artifact_dir.mkdir(parents=True, exist_ok=True)
        manifest = self.artifact_manifest()
        path = self.artifact_dir / "manifest.json"
        path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
        storage_uri: str | None = None
        storage_key: str | None = None
        checkpoint_manager = getattr(self, "checkpoint_manager", None)
        storage = getattr(checkpoint_manager, "storage", None) if checkpoint_manager is not None else None
        if storage is not None:
            try:
                from ..memory.artifacts import manifest_storage_key

                experiment = str(
                    getattr(self, "experiment_name", None)
                    or (self.artifact_dir.name if self.artifact_dir is not None else "run")
                )
                storage_key = manifest_storage_key(experiment)
                storage_uri = storage.save_json(storage_key, manifest)
            except Exception as exc:  # noqa: BLE001
                self.event_log.emit(
                    "storage_manifest_error",
                    "failed to mirror artifact manifest to storage backend",
                    step=self.state.step,
                    exception=repr(exc),
                )
        config: dict[str, Any] = {"path": str(path)}
        if storage_uri is not None:
            config["storage_uri"] = storage_uri
        if storage_key is not None:
            config["storage_key"] = storage_key
        self.graph.add_node(
            GraphNode(
                name="artifact_manifest",
                kind="artifact",
                config=config,
            )
        )
        return path

    def finish_result(self) -> RuntimeResult:
        try:
            self._require_checkpoint_recovery()
        except RuntimeError:
            self.state.status = "failed"
        if not getattr(self, "_finished", False):
            self._capture_policy_knobs()
            try:
                if self.memory is not None:
                    self.memory.flush()
                self.save_manifest()
            finally:
                try:
                    if self.memory is not None:
                        self.memory.close()
                finally:
                    self._shutdown_backend()
            self._finished = True
        return RuntimeResult(
            state=self.state,
            graph=self.graph,
            events=self.event_log,
            report=self.report,
            agent_plan=self.agent_plan,
        )

    def _finish_result(self) -> RuntimeResult:
        return self.finish_result()

    def _shutdown_backend(self) -> None:
        backend = getattr(self, "backend", None)
        shutdown = getattr(backend, "shutdown", None)
        if callable(shutdown):
            shutdown()
