"""Sidecar checkpoint publish/restore and distributed payload sync for ForeignTrainerAdapter."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ...core.bridge import BridgeStepResult
from ...governance.step_validation import step_sync_marker, validate_step_index
from ...orchestration.agent_checkpoint import (
    collect_agent_checkpoint_state,
    prepare_agent_checkpoint_restore,
    restore_agent_checkpoint_state,
)
from .._control_sync import ControlStepSync
from .types import _ForeignAdapterContext


class _ForeignCheckpointMixin(_ForeignAdapterContext):
    """Sidecar checkpoint publication, restoration, and control payload serialization."""

    def publish_checkpoint(
        self,
        *,
        step: int | None = None,
        required: bool = False,
        collective: bool = True,
    ) -> Path | str | None:
        """Publish the WeTrain sidecar after a foreign framework checkpoint.

        Foreign frameworks remain responsible for model, optimizer and data
        state. This method persists only the matching control-plane snapshot.
        Collective callers must enter on every rank. Use ``collective=False``
        when the framework invokes its save callback only on the writer rank.
        """
        if self._control_failed:
            raise RuntimeError("foreign control recovery is required; rebuild the adapter after framework recovery")
        is_dist = False
        phase = "checkpoint-preflight"
        try:
            is_dist, rank, dist_mod = self._dist_info()
            writer_only = is_dist and not collective
            if writer_only:
                if rank != 0:
                    return None
                is_dist, dist_mod = False, None
            sync = None
            if is_dist and self.distributed_sync and collective:
                assert dist_mod is not None
                sync = ControlStepSync(dist_mod, self._control_sequence, step_sync_marker(step))

            def preflight() -> tuple[str, int, bool]:
                if self._native_controls_restore_pending:
                    raise RuntimeError("restore native controls before publishing a WeTrain sidecar")
                checkpoint_step = (
                    validate_step_index(step, name="checkpoint step") if step is not None else None
                )
                state_step = validate_step_index(self.bridge.state.step, name="state step")
                if checkpoint_step is not None and state_step != checkpoint_step:
                    raise ValueError(
                        f"WeTrain state is at step {state_step}, "
                        f"but the framework checkpoint is at step {checkpoint_step}"
                    )
                configured = self.bridge.checkpoint_manager is not None
                if required and not configured:
                    raise RuntimeError("WeTrain sidecar checkpoints are disabled for this experiment")
                return self.bridge.experiment_name, state_step, configured

            phase = "checkpoint-preflight"
            contract = sync.run(phase, preflight, require_equal=True) if sync is not None else preflight()
            if not contract[2]:
                if not writer_only:
                    self._control_sequence += 1
                return None

            phase = "checkpoint-publish"

            def save() -> Path | str | None:
                if not is_dist or rank == 0:
                    saved = self.bridge.save_checkpoint()
                    if required and saved is None:
                        raise RuntimeError("WeTrain did not publish the required sidecar checkpoint")
                    return saved
                return None

            result = sync.run(phase, save) if sync is not None else save()
            if not writer_only:
                self._control_sequence += 1
            return result
        except Exception as exc:  # noqa: BLE001
            self._control_failed = True
            self.bridge.state.status = "failed"
            self.bridge.state.diagnostics["mutation_recovery_required"] = True
            self.bridge.state.diagnostics["foreign_control_error"] = {
                "phase": phase,
                "sequence": self._control_sequence,
                "exception": repr(exc),
            }
            if is_dist:
                self.bridge.state.diagnostics["distributed_sync_error"] = repr(exc)
            raise RuntimeError(f"Foreign {phase} failed; training must stop: {exc}") from exc

    def restore_checkpoint(self, *, step: int) -> None:
        """Restore the exact WeTrain sidecar paired with a native checkpoint.

        The native framework must restore its own checkpoint first. In a
        distributed run rank 0 reads the sidecar and broadcasts it so all ranks
        validate and restore the same control-plane state. Call
        :meth:`restore_native_controls` once native targets are bound and before
        the next update.
        """
        if self._control_failed:
            raise RuntimeError("foreign control recovery is required; rebuild the adapter after framework recovery")
        is_dist = False
        phase = "checkpoint-restore-preflight"
        normalized_step: int | None = None

        def validate_payload(payload: Any) -> dict[str, Any]:
            if not isinstance(payload, dict):
                raise ValueError("WeTrain sidecar must contain an object")
            experiment = payload.get("experiment")
            if experiment is not None and experiment != self.bridge.experiment_name:
                raise ValueError("WeTrain sidecar belongs to a different experiment")
            state = payload.get("state")
            if (
                not isinstance(state, dict)
                or type(state.get("step")) is not int
                or state["step"] != normalized_step
            ):
                raise ValueError(
                    f"WeTrain sidecar state step does not match native checkpoint step {normalized_step}"
                )
            if "step" in payload and (
                type(payload["step"]) is not int or payload["step"] != normalized_step
            ):
                raise ValueError(f"WeTrain sidecar step does not match native checkpoint step {normalized_step}")
            return payload

        try:
            is_dist, rank, dist_mod = self._dist_info() if self.distributed_sync else (False, 0, None)
            sync = None
            if is_dist:
                assert dist_mod is not None
                sync = ControlStepSync(dist_mod, self._control_sequence, step_sync_marker(step))

            def preflight() -> tuple[str, int, bool]:
                nonlocal normalized_step
                normalized_step = validate_step_index(step, name="checkpoint step")
                if self.bridge.checkpoint_manager is None:
                    raise RuntimeError("WeTrain sidecar checkpoints are disabled for this experiment")
                return self.bridge.experiment_name, self.bridge.state.step, True

            phase = "checkpoint-restore-preflight"
            if sync is not None:
                sync.run(phase, preflight, require_equal=True)
            else:
                preflight()

            phase = "checkpoint-restore-load"

            def load() -> Any:
                if is_dist and rank != 0:
                    return None
                manager = self.bridge.checkpoint_manager
                assert manager is not None
                assert normalized_step is not None
                payload = manager.load_step(normalized_step)
                if payload is None:
                    raise ValueError(f"WeTrain sidecar checkpoint for native step {normalized_step} is missing")
                validated = validate_payload(payload)
                return sync.encode(validated) if sync is not None else validated

            encoded_or_payload = sync.run(phase, load) if sync is not None else load()
            payload = sync.broadcast(encoded_or_payload) if sync is not None else encoded_or_payload
            payload = validate_payload(payload)

            def restore() -> None:
                if not self.bridge.restore_from_payload(payload):
                    raise ValueError("WeTrain sidecar has no valid runtime state")
                assert normalized_step is not None
                if self.bridge.state.step != normalized_step:
                    raise ValueError(
                        f"restored WeTrain state is at step {self.bridge.state.step}, "
                        f"expected native step {normalized_step}"
                    )

            phase = "checkpoint-restore"
            if sync is not None:
                sync.run(phase, restore)
            else:
                restore()
            self._native_controls_restore_pending = any(
                count > 0 for count in self.bridge.intervention_tracker.counts.values()
            )
            self._control_sequence += 1
        except Exception as exc:  # noqa: BLE001
            self._control_failed = True
            self.bridge.state.status = "failed"
            self.bridge.state.diagnostics["mutation_recovery_required"] = True
            self.bridge.state.diagnostics["foreign_control_error"] = {
                "phase": phase,
                "sequence": self._control_sequence,
                "exception": repr(exc),
            }
            if is_dist:
                self.bridge.state.diagnostics["distributed_sync_error"] = repr(exc)
            raise RuntimeError(f"Foreign {phase} failed; training must stop: {exc}") from exc

    def _control_payload(self, result: BridgeStepResult, *, save_checkpoint: bool) -> dict[str, Any]:
        payload = {
            "should_stop": bool(result.should_stop),
            "goal_reached": bool(result.goal_reached),
            "max_steps_reached": bool(result.max_steps_reached),
            "status": result.state.status,
            "step": result.state.step,
            "epoch": result.state.epoch,
            "graph": result.graph.snapshot(),
            "graph_state": result.graph.checkpoint_state(),
            "optimization": dict(result.state.optimization),
            "data": dict(result.state.data),
            "learning_rate": result.state.learning_rate,
            "interventions": self.bridge.intervention_tracker.to_dict(),
            "mutations": [
                {"action": item.action, "affected_fields": list(item.affected_fields), "value": item.value}
                for item in result.mutations
            ],
            "mutation": (
                {
                    "action": result.last_mutation.action,
                    "affected_fields": list(result.last_mutation.affected_fields),
                    "value": result.last_mutation.value,
                }
                if result.last_mutation is not None
                else None
            ),
            "save_checkpoint": bool(save_checkpoint),
            "writeback_contract": self._writeback_contract(),
        }
        agent_state = collect_agent_checkpoint_state(self.bridge.agents)
        if agent_state is not None:
            payload["agent_state"] = agent_state
        rollback_state = self.bridge.active_rollback_guard().checkpoint_state(self.bridge.agents)
        if rollback_state is not None:
            payload["rollback_state"] = rollback_state
        return payload

    def _restore_control_payload(self, result: BridgeStepResult, payload: dict[str, Any]) -> None:
        from ...governance.mutation_handler import MutationResult

        agent_restore = prepare_agent_checkpoint_restore(
            {"agent_state": payload.get("agent_state")}, self.bridge.agents
        )
        rollback_guard = self.bridge.active_rollback_guard()
        rollback_restore = rollback_guard.prepare_checkpoint_restore(
            payload.get("rollback_state"),
            self.bridge.agents,
            graph_loader=self.bridge._graph_from_snapshot,
            state_loader=lambda data: self.bridge._state_from_checkpoint_data(data, force_running=False),
        )
        result.should_stop = bool(payload["should_stop"])
        result.goal_reached = bool(payload["goal_reached"])
        result.max_steps_reached = bool(payload["max_steps_reached"])
        result.state.status = str(payload["status"])
        result.state.step = int(payload["step"])
        result.state.epoch = int(payload["epoch"])
        if "graph_state" in payload:
            self.bridge._restore_graph_inplace(payload["graph"], payload["graph_state"])
        else:
            self.bridge._restore_graph_inplace(payload["graph"])
        result.state.optimization.clear()
        result.state.optimization.update(payload["optimization"])
        result.state.data.clear()
        result.state.data.update(payload["data"])
        result.state.learning_rate = payload["learning_rate"]
        tracker = payload["interventions"]
        self.bridge.intervention_tracker.counts = dict(tracker["counts"])
        self.bridge.intervention_tracker.last_steps = dict(tracker["last_steps"])
        result.state.diagnostics["intervention_counts"] = dict(self.bridge.intervention_tracker.counts)
        result.state.diagnostics["intervention_last_steps"] = dict(self.bridge.intervention_tracker.last_steps)
        result.mutations = [MutationResult(**item) for item in payload["mutations"]]
        result.last_mutation = MutationResult(**payload["mutation"]) if payload["mutation"] is not None else None
        restore_agent_checkpoint_state(agent_restore)
        rollback_guard.pending[:] = rollback_restore
        for pending in rollback_guard.pending:
            pending.timeline_id = result.state.timeline_id
        self.bridge.pending_rollbacks = rollback_guard.pending
        result.state.diagnostics["pending_rollbacks"] = len(rollback_guard.pending)
