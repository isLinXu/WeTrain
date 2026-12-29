"""Checkpoint snapshot, save, and restore mixin for :class:`_RuntimeCore`."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import fields
from math import isfinite
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..governance import InterventionPolicy, InterventionTracker
from ..governance.mutation_handler import MutationHandler
from ..governance.rollback import PendingRollback, RollbackPolicy
from ..governance.rollback_guard import RollbackGuard
from ..governance.supervisor import HumanSupervisor
from ..memory import ExperimentMemory
from ..memory.checkpoint import CheckpointManager
from ..memory.reporting import RunReport
from ..orchestration.agent_checkpoint import (
    collect_agent_checkpoint_state,
    prepare_agent_checkpoint_restore,
    restore_agent_checkpoint_state,
)
from ..orchestration.agent_orchestrator import AgentOrchestrator
from ..orchestration.agent_shared import SharedAgentBus
from ..orchestration.async_agent import AsyncAgentConfig
from ..orchestration.coordination import RuntimeAgentCoordinator, RuntimeBlackboard
from .events import EventLog
from .goal import Goal
from .graph import Graph, GraphEdge, GraphNode
from .protocols import DistributedCheckpointCoordinator
from .state import StateHistoryConfig, TrainingState
from .state_layers import create_layer

_LEGACY_GRAPH_STATE = object()


class _RuntimeCheckpointMixin:
    """Checkpoint serialization, distributed write coordination, and restore logic."""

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

    def snapshot(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "experiment": self.experiment_name,
            "state": self.state.to_dict(),
            "graph": self.graph.snapshot(),
            "graph_state": self.graph.checkpoint_state(),
            "coordination_state": self.agent_coordinator.checkpoint_state(),
            "control_state": {
                "schema_version": 1,
                "interventions": self.intervention_tracker.to_dict(),
            },
        }
        backend = getattr(self, "backend", None)
        if backend is not None and callable(getattr(backend, "save_weights", None)):
            # Marker so resume can require the sidecar instead of silently
            # continuing with freshly initialized torch weights.
            payload["torch_weights"] = "sidecar"
        agent_state = collect_agent_checkpoint_state(getattr(self, "agents", ()))
        if agent_state is not None:
            payload["agent_state"] = agent_state
        rollback_state = self.active_rollback_guard().checkpoint_state(getattr(self, "agents", ()))
        if rollback_state is not None:
            payload["rollback_state"] = rollback_state
        return payload

    def save_checkpoint(self) -> Path | str | None:
        self._require_checkpoint_recovery()
        if self.checkpoint_manager is None:
            return None
        backend = getattr(self, "backend", None)
        worker = getattr(self, "_active_async_agent_worker", None)
        locally_ready = True
        readiness_error: Exception | None = None
        if worker is not None:
            try:
                locally_ready = bool(worker.checkpoint_safe())
            except Exception as exc:
                locally_ready = False
                readiness_error = exc
        distributed_active = getattr(backend, "_distributed_active", None)
        if callable(distributed_active) and distributed_active():
            coordinate_ready = getattr(backend, "coordinate_checkpoint_readiness", None)
            if not callable(coordinate_ready):
                raise RuntimeError("Distributed backend cannot coordinate async checkpoint readiness")
            try:
                all_checks_succeeded = bool(coordinate_ready(readiness_error is None))
                globally_ready = bool(coordinate_ready(locally_ready))
            except Exception as exc:
                raise RuntimeError("Failed to coordinate async checkpoint readiness") from exc
            if not all_checks_succeeded:
                raise RuntimeError("Distributed async checkpoint readiness check failed") from readiness_error
            checkpoint_ready = globally_ready
        elif readiness_error is not None:
            raise readiness_error
        else:
            checkpoint_ready = locally_ready
        if not checkpoint_ready:
            self.event_log.emit(
                "checkpoint_skipped",
                "async Agent work or unapplied outcomes remain; keeping the previous consistent checkpoint",
                step=self.state.step,
            )
            return None

        with ExitStack() as locks:
            if worker is not None:
                for agent in getattr(self, "agents", ()):
                    locks.enter_context(worker.lock_for(agent))
            return self._save_checkpoint_payload(backend)

    def _save_checkpoint_payload(self, backend: Any) -> Path | str | None:
        manager = self.checkpoint_manager
        if manager is None:
            return None
        distributed_active = getattr(backend, "_distributed_active", None)
        is_distributed = callable(distributed_active) and distributed_active()
        coordinate_ready = getattr(backend, "coordinate_checkpoint_readiness", None)
        if is_distributed and (
            not isinstance(backend, DistributedCheckpointCoordinator) or not callable(coordinate_ready)
        ):
            raise RuntimeError(
                "Distributed backend must implement DistributedCheckpointCoordinator"
            )

        checkpoint_ready = getattr(backend, "checkpoint_ready", None)
        locally_ready = True
        readiness_error: Exception | None = None
        if callable(checkpoint_ready):
            try:
                locally_ready = bool(checkpoint_ready())
            except Exception as exc:
                locally_ready = False
                readiness_error = exc

        if is_distributed:
            assert callable(coordinate_ready)
            try:
                all_checks_succeeded = bool(coordinate_ready(readiness_error is None))
                globally_ready = bool(coordinate_ready(locally_ready))
            except Exception as exc:
                raise RuntimeError("Failed to coordinate distributed checkpoint readiness") from exc
            if not all_checks_succeeded:
                raise RuntimeError("Distributed checkpoint readiness check failed") from readiness_error
            if not globally_ready:
                return None
        elif readiness_error is not None:
            raise readiness_error
        elif not locally_ready:
            return None

        # FSDP/ZeRO gathers are collective: every rank enters export first.
        # Only rank 0 then persists sidecar bytes + JSON.
        writer = not self._should_skip_checkpoint_write(backend)
        weights_bytes = self._collect_torch_weight_bytes(backend)

        result: Path | str | None = None
        write_error: Exception | None = None
        if writer:
            try:
                if weights_bytes is None:
                    self._save_torch_weights(backend, step=self.state.step)
                    result = manager.save(self.state.step, self.snapshot())
                else:
                    result = manager.save_with_weights(self.state.step, self.snapshot(), weights_bytes)
            except Exception as exc:
                write_error = exc

        if is_distributed:
            assert callable(coordinate_ready)
            try:
                globally_written = bool(coordinate_ready(write_error is None))
            except Exception as exc:
                raise RuntimeError("Failed to coordinate distributed checkpoint publication") from exc
            if not globally_written:
                if write_error is not None:
                    raise write_error
                raise RuntimeError("Checkpoint publication failed on the writer rank")
        elif write_error is not None:
            raise write_error
        return result

    def _collect_torch_weight_bytes(self, backend: Any) -> bytes | None:
        """Return writer-rank weight bytes; ``None`` means use path-based save."""
        if backend is None:
            return None
        export_checkpoint_weights = getattr(backend, "export_checkpoint_weights", None)
        if callable(export_checkpoint_weights):
            data = export_checkpoint_weights()
            return bytes(data) if isinstance(data, (bytes, bytearray)) else b""
        save_weights_bytes = getattr(backend, "save_weights_bytes", None)
        if callable(save_weights_bytes):
            data = save_weights_bytes()
            return bytes(data) if isinstance(data, (bytes, bytearray)) else b""
        return None

    def _should_skip_checkpoint_write(self, backend: Any) -> bool:
        """Only rank 0 writes checkpoints when a process group is active."""
        if backend is None:
            return False
        distributed_active = getattr(backend, "_distributed_active", None)
        if not callable(distributed_active) or not distributed_active():
            return False
        execution = getattr(backend, "execution", None)
        rank = int(getattr(execution, "rank", 0) or 0)
        return rank != 0

    def _save_torch_weights(self, backend: Any, *, step: int) -> None:
        """Path-based local sidecar save used when bytes export is unavailable."""
        if backend is None or self.checkpoint_manager is None:
            return
        save_weights = getattr(backend, "save_weights", None)
        weights_sidecar_path = getattr(backend, "weights_sidecar_path", None)
        if callable(save_weights) and callable(weights_sidecar_path) and self.checkpoint_manager.storage is None:
            json_path = self.checkpoint_manager.path_for_step(step)
            save_weights(weights_sidecar_path(json_path))

    def restore_latest_checkpoint(self) -> bool:
        if self.checkpoint_manager is None:
            return False
        payload = self.checkpoint_manager.load_latest()
        if payload is None:
            return False
        return self.restore_from_payload(payload)

    def restore_from_payload(self, payload: dict[str, Any]) -> bool:
        """Validate control state before loading weights and publishing recovery.

        Backend loaders can partially mutate native state before raising. Such
        failures require a successful weight restore before this runtime is reused.
        """
        state_data = payload.get("state")
        if not isinstance(state_data, dict):
            return False

        state = self._state_from_checkpoint_data(
            deepcopy(state_data),
            fallback_history_config=self.state.history_config,
            force_running=True,
        )

        graph_data = payload.get("graph")
        restored_graph = None
        if "graph_state" in payload and graph_data is None:
            raise ValueError("Resume failed: graph_state requires a graph object")
        if isinstance(graph_data, dict) and (graph_data or "graph_state" in payload):
            if "graph_state" in payload:
                restored_graph = self._graph_from_snapshot(
                    deepcopy(graph_data), graph_state=deepcopy(payload["graph_state"]),
                )
            else:
                restored_graph = self._graph_from_snapshot(deepcopy(graph_data))
        elif graph_data is not None and not isinstance(graph_data, dict):
            raise ValueError("Resume failed: graph must be an object")

        has_agent_plan = isinstance(graph_data, dict) and "agent_plan" in graph_data
        legacy_coordination = None
        if has_agent_plan:
            assert isinstance(graph_data, dict)
            plan_node = graph_data["agent_plan"]
            if not isinstance(plan_node, dict):
                raise ValueError("Resume failed: legacy agent_plan node must be an object")
            plan_config = plan_node.get("config")
            if not isinstance(plan_config, dict):
                raise ValueError("Resume failed: legacy agent_plan config must be an object")
            legacy_coordination = plan_config.get("coordination")
        self.agent_coordinator.validate_checkpoint_state(
            payload.get("coordination_state"),
            has_agent_plan=has_agent_plan,
            legacy_coordination=legacy_coordination,
            saved_present="coordination_state" in payload,
        )

        control = payload.get("control_state", {})
        if not isinstance(control, dict) or control.get("schema_version", 1) != 1:
            raise ValueError("Resume failed: unsupported control_state schema")
        tracker = control.get("interventions", {})
        if not isinstance(tracker, dict):
            raise ValueError("Resume failed: interventions must be an object")
        # Legacy checkpoints may only contain diagnostic counters. Preserve
        # consumed budgets on in-process recovery, even from an older snapshot.
        counts = tracker.get("counts", state.diagnostics.get("intervention_counts", {}))
        last_steps = tracker.get("last_steps", state.diagnostics.get("intervention_last_steps", {}))
        if not isinstance(counts, dict) or not isinstance(last_steps, dict):
            raise ValueError("Resume failed: intervention counters must be objects")
        from ..governance import canonical_action

        restored_counts: dict[str, int] = {}
        restored_steps: dict[str, int] = {}
        for action, count in counts.items():
            key = canonical_action(action)
            restored_counts[key] = restored_counts.get(key, 0) + self._checkpoint_counter(count, "intervention count")
            restored_steps[key] = max(
                restored_steps.get(key, -1),
                self._checkpoint_counter(last_steps.get(action, state.step), "intervention step"),
            )
        agent_restore = prepare_agent_checkpoint_restore(payload, getattr(self, "agents", ()))
        rollback_guard = self.active_rollback_guard()
        rollback_restore = rollback_guard.prepare_checkpoint_restore(
            payload.get("rollback_state"),
            getattr(self, "agents", ()),
            graph_loader=self._graph_from_snapshot,
            state_loader=lambda data: self._state_from_checkpoint_data(data, force_running=False),
        )
        restore_weights = self._prepare_torch_restore(payload, restored_step=state.step)
        mutation_handler = getattr(self, "mutation_handler", None)
        handler_recovery_required = bool(getattr(mutation_handler, "recovery_required", False))
        if (getattr(self, "_checkpoint_restore_failed", False)
                or ((handler_recovery_required or self.state.diagnostics.get("mutation_recovery_required"))
                    and self.backend is not None)) and restore_weights is None:
            raise ValueError("Resume failed: native weights must be restored before clearing backend recovery")
        # Even a partially failed native restore invalidates prior observations.
        self.state.advance_timeline()
        if restore_weights is not None:
            try:
                restore_weights()
                restore_agent_checkpoint_state(agent_restore)
            except Exception as exc:
                self._checkpoint_restore_failed = True
                self._checkpoint_restore_error = repr(exc)
                if mutation_handler is not None:
                    mutation_handler.latch_recovery_required(exc)
                self.state.status = "failed"
                self.state.diagnostics["mutation_recovery_required"] = True
                self.state.diagnostics["checkpoint_restore_error"] = repr(exc)
                raise
        else:
            try:
                restore_agent_checkpoint_state(agent_restore)
            except Exception as exc:
                self._checkpoint_restore_failed = True
                self._checkpoint_restore_error = repr(exc)
                if mutation_handler is not None:
                    mutation_handler.latch_recovery_required(exc)
                self.state.status = "failed"
                self.state.diagnostics["mutation_recovery_required"] = True
                self.state.diagnostics["checkpoint_restore_error"] = repr(exc)
                raise

        # All parsing and native loading completed. Preserve references held by
        # providers and services while publishing the staged control state.
        for item in fields(TrainingState):
            if item.init:
                setattr(self.state, item.name, getattr(state, item.name))
        state = self.state
        if restored_graph is not None:
            self._publish_restored_graph(restored_graph)
        rollback_guard.pending[:] = rollback_restore
        for pending in rollback_guard.pending:
            pending.timeline_id = state.timeline_id
        self.pending_rollbacks = rollback_guard.pending
        state.diagnostics["pending_rollbacks"] = len(rollback_guard.pending)
        for action, count in restored_counts.items():
            self.intervention_tracker.counts[action] = max(self.intervention_tracker.counts.get(action, 0), count)
            if count:
                self.intervention_tracker.last_steps[action] = max(
                    self.intervention_tracker.last_steps.get(action, -1), restored_steps[action],
                )
        state.diagnostics["intervention_counts"] = dict(self.intervention_tracker.counts)
        state.diagnostics["intervention_last_steps"] = dict(self.intervention_tracker.last_steps)
        self._checkpoint_restore_failed = False
        self._checkpoint_restore_error = None
        if mutation_handler is not None:
            mutation_handler.clear_recovery_required()
        if (restore_weights is not None or handler_recovery_required
                or (self.backend is None and state.diagnostics.get("mutation_recovery_required"))):
            state.diagnostics.pop("mutation_recovery_required", None)
            state.diagnostics.pop("mutation_restore_error", None)
            state.diagnostics.pop("checkpoint_restore_error", None)

        if hasattr(self, "_best_value"):
            self._best_value = state.best_metric
        if hasattr(self, "resumed"):
            self.resumed = True
        return True

    @staticmethod
    def _checkpoint_counter(value: Any, name: str) -> int:
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"Resume failed: {name} must be a non-negative integer")
        return int(value)

    @classmethod
    def _state_from_checkpoint_data(
        cls,
        state_data: dict[str, Any],
        *,
        fallback_history_config: StateHistoryConfig | None = None,
        force_running: bool,
    ) -> TrainingState:
        if not isinstance(state_data, dict):
            raise ValueError("Resume failed: checkpoint state must be an object")
        state = TrainingState(
            history_config=deepcopy(fallback_history_config or StateHistoryConfig())
        )
        state.step = cls._checkpoint_counter(state_data.get("step", 0), "state.step")
        state.epoch = cls._checkpoint_counter(state_data.get("epoch", 0), "state.epoch")
        saved_status = state_data.get("status", "initialized")
        if not isinstance(saved_status, str):
            raise ValueError("Resume failed: state.status must be a string")
        state.status = "running" if force_running else saved_status
        state.metrics = create_layer("metrics", dict(state_data.get("metrics", {})))
        state.optimization = create_layer("optimization", dict(state_data.get("optimization", {})))
        state.representation = create_layer("representation", dict(state_data.get("representation", {})))
        state.runtime = create_layer("runtime", dict(state_data.get("runtime", {})))
        state.data = create_layer("data", dict(state_data.get("data", {})))
        state.learning_rate = state_data.get("learning_rate")
        state.best_metric = state_data.get("best_metric")
        state.goal_progress = state_data.get("goal_progress")
        state.diagnostics = create_layer("diagnostics", dict(state_data.get("diagnostics", {})))
        history = state_data.get("history", {})
        categorical_history = state_data.get("categorical_history", {})
        if not isinstance(history, dict) or not isinstance(categorical_history, dict):
            raise ValueError("Resume failed: state histories must be objects")
        state.history = {
            name: [(int(step), float(value)) for step, value in series]
            for name, series in history.items()
        }
        state.categorical_history = {
            name: [(int(step), str(value)) for step, value in series]
            for name, series in categorical_history.items()
        }
        history_config = state_data.get("history_config")
        if isinstance(history_config, dict):
            state.history_config = StateHistoryConfig(
                enabled=bool(history_config.get("enabled", True)),
                layers=set(history_config.get("layers", [])),
                include_scalars=bool(history_config.get("include_scalars", True)),
                max_points=history_config.get("max_points"),
            )
        state.coerce_layers()
        return state

    def _require_checkpoint_recovery(self) -> None:
        if getattr(self, "_checkpoint_restore_failed", False):
            self.state.status = "failed"
            self.state.diagnostics["mutation_recovery_required"] = True
            error = getattr(self, "_checkpoint_restore_error", None)
            if error is not None:
                self.state.diagnostics["checkpoint_restore_error"] = error
            raise RuntimeError("Checkpoint weight restore failed; restore native weights before continuing")
        mutation_handler = getattr(self, "mutation_handler", None)
        if mutation_handler is not None and getattr(mutation_handler, "recovery_required", False):
            self.state.status = "failed"
            self.state.diagnostics["mutation_recovery_required"] = True
            if mutation_handler._recovery_error is not None:
                self.state.diagnostics.setdefault("mutation_restore_error", mutation_handler._recovery_error)
            raise RuntimeError("Backend recovery is required before continuing")
        if self.state.diagnostics.get("mutation_recovery_required"):
            self.state.status = "failed"
            raise RuntimeError("Backend recovery is required before continuing")

    def _prepare_torch_restore(self, payload: dict[str, Any], *, restored_step: int) -> Callable[[], None] | None:
        """Resolve required sidecars without mutating native or control state."""
        if "torch_weights_ref" in payload and payload.get("torch_weights") != "sidecar":
            raise ValueError("Resume failed: weights reference requires the sidecar marker")
        if payload.get("torch_weights") != "sidecar":
            return None
        backend = getattr(self, "backend", None)
        load_weights = getattr(backend, "load_weights", None)
        load_weights_bytes = getattr(backend, "load_weights_bytes", None)
        weights_sidecar_path = getattr(backend, "weights_sidecar_path", None)
        manager = getattr(self, "checkpoint_manager", None)
        can_load_path = callable(load_weights) and (
            "torch_weights_ref" in payload or callable(weights_sidecar_path)
        )
        can_load_bytes = callable(load_weights_bytes)
        if manager is None or (not can_load_path and not can_load_bytes):
            raise ValueError(
                "Resume failed: checkpoint requires torch weights but the runtime backend "
                "cannot load a weights sidecar."
            )
        if "torch_weights_ref" in payload:
            reference = payload["torch_weights_ref"]
            data = manager.load_referenced_weights(restored_step, reference)
            if callable(load_weights_bytes):
                return lambda: load_weights_bytes(data)
            if manager.storage is None and callable(load_weights):
                path = manager.weights_path_for_reference(restored_step, reference)
                return lambda: load_weights(path)
            raise ValueError("Resume failed: versioned storage weights require load_weights_bytes()")
        if manager.storage is not None or not can_load_path:
            if not callable(load_weights_bytes):
                raise ValueError(
                    "Resume failed: checkpoint requires torch weight bytes but the runtime "
                    "backend cannot load_weights_bytes()."
                )
            data = manager.load_legacy_weights_bytes(restored_step)
            if data is None:
                raise ValueError(
                    f"Resume failed: torch weights sidecar missing for step {restored_step} "
                    f"in checkpoint storage."
                )
            return lambda: load_weights_bytes(data)
        assert callable(weights_sidecar_path) and callable(load_weights)
        weights_path = weights_sidecar_path(manager.path_for_step(restored_step))
        if not weights_path.exists():
            # Fall back to bytes API for managers that store weights beside JSON.
            data = manager.load_legacy_weights_bytes(restored_step)
            if data is not None and callable(load_weights_bytes):
                return lambda: load_weights_bytes(data)
            raise ValueError(
                f"Resume failed: torch weights sidecar missing for step {restored_step} "
                f"at {weights_path}."
            )
        return lambda: load_weights(weights_path)

    def _restore_graph_inplace(self, graph_data: dict[str, Any], graph_state: Any = _LEGACY_GRAPH_STATE) -> None:
        """Rebuild nodes and edges in place from a Graph.snapshot() dict."""
        self._publish_restored_graph(self._graph_from_snapshot(graph_data, graph_state=graph_state))

    def _publish_restored_graph(self, graph: Graph) -> None:
        self.graph.clear()
        for node in graph.nodes.values():
            self.graph.add_node(node)
        for edge in graph.edges:
            self.graph.add_edge(edge)

    @staticmethod
    def _graph_from_snapshot(graph_data: dict[str, Any], graph_state: Any = _LEGACY_GRAPH_STATE) -> Graph:
        if not isinstance(graph_data, dict):
            raise ValueError("Resume failed: graph must be an object")
        graph = Graph()
        for name, info in graph_data.items():
            if not isinstance(info, dict):
                raise ValueError(f"Resume failed: graph node {name!r} must be an object")
            graph.add_node(
                GraphNode(
                    name=str(name),
                    kind=str(info.get("kind", "model")),
                    config=dict(info.get("config", {})),
                )
            )

        if graph_state is _LEGACY_GRAPH_STATE:
            # Old checkpoint payloads only stored adjacency names. Keep reading
            # them with the historical defaults until they are saved again.
            for name, info in graph_data.items():
                for target in info.get("dependents", []):
                    if target in graph.nodes:
                        graph.add_edge(GraphEdge(source=str(name), target=str(target)))
            return graph

        if not isinstance(graph_state, dict) or type(graph_state.get("schema_version")) is not int:
            raise ValueError("Resume failed: graph_state must have an integer schema_version")
        if graph_state["schema_version"] != 1:
            raise ValueError(f"Resume failed: unsupported graph_state schema {graph_state['schema_version']!r}")
        edges = graph_state.get("edges")
        if not isinstance(edges, list):
            raise ValueError("Resume failed: graph_state.edges must be a list")
        for index, item in enumerate(edges):
            if not isinstance(item, dict):
                raise ValueError(f"Resume failed: graph_state edge {index} must be an object")
            source = item.get("source")
            target = item.get("target")
            edge_type = item.get("edge_type")
            weight = item.get("weight")
            metadata = item.get("metadata")
            if not isinstance(source, str) or not isinstance(target, str) or not isinstance(edge_type, str):
                raise ValueError(f"Resume failed: graph_state edge {index} has invalid endpoints or type")
            if isinstance(weight, bool) or not isinstance(weight, (int, float)):
                raise ValueError(f"Resume failed: graph_state edge {index} has invalid weight")
            try:
                numeric_weight = float(weight)
            except (OverflowError, TypeError, ValueError) as exc:
                raise ValueError(f"Resume failed: graph_state edge {index} has invalid weight") from exc
            if not isfinite(numeric_weight):
                raise ValueError(f"Resume failed: graph_state edge {index} has invalid weight")
            if not isinstance(metadata, dict):
                raise ValueError(f"Resume failed: graph_state edge {index} metadata must be an object")
            if source not in graph.nodes or target not in graph.nodes:
                raise ValueError(f"Resume failed: graph_state edge {index} references a missing node")
            graph.add_edge(GraphEdge(
                source=source,
                target=target,
                edge_type=edge_type,
                weight=numeric_weight,
                metadata=deepcopy(metadata),
            ))

        # The compact adjacency view remains for old consumers. Reject a new
        # checkpoint if its redundant topology disagrees with the full edge list.
        for name, info in graph_data.items():
            for field_name, expected in (
                ("dependencies", graph.dependencies(name)),
                ("dependents", graph.dependents(name)),
            ):
                if field_name not in info:
                    continue
                actual = info[field_name]
                if (not isinstance(actual, list) or any(not isinstance(value, str) for value in actual)
                        or actual != expected):
                    raise ValueError(f"Resume failed: graph.{name}.{field_name} disagrees with graph_state.edges")
        return graph

    def restore_runtime_snapshot(self, pending: PendingRollback) -> None:
        self.active_rollback_guard().restore(pending, self.graph, self.state, self.mutations)
