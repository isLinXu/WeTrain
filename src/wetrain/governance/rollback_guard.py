from __future__ import annotations

from collections.abc import Callable, Iterable
from copy import deepcopy
from dataclasses import dataclass, field, replace
from math import isfinite
from typing import Any

from ..core.events import EventLog
from ..core.goal import Goal
from ..core.graph import Graph
from ..core.state import TrainingState
from ..memory.outcome import MutationOutcome, OutcomeEvaluator
from ..orchestration.agent_checkpoint import _agent_tree
from .mutation_handler import MutationHandler
from .rollback import PendingRollback, RollbackPolicy, RollbackSnapshot, snapshot_for_rollback
from .rsi_safety import RSISafetyGuard


def _is_finite_number(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return isfinite(float(value))
    except (OverflowError, TypeError, ValueError):
        return False


def _validate_json_value(value: Any, path: str) -> None:
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float):
        if not isfinite(value):
            raise ValueError(f"Rollback checkpoint contains a non-finite number at {path}")
        return
    if isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _validate_json_value(item, f"{path}[{index}]")
        return
    if isinstance(value, dict) and all(isinstance(key, str) for key in value):
        for key, item in value.items():
            _validate_json_value(item, f"{path}.{key}")
        return
    raise ValueError(f"Rollback checkpoint value is not JSON-native at {path}")


@dataclass
class RollbackGuard:
    """Manage intervention rollback watches and restores independently of Runtime."""

    policy: RollbackPolicy | None = None
    pending: list[PendingRollback] = field(default_factory=list)
    outcome_evaluator: OutcomeEvaluator = field(default_factory=OutcomeEvaluator)
    safety_guard: RSISafetyGuard | None = None

    def snapshot_before(self, decision: Any, graph: Graph, state: TrainingState) -> RollbackSnapshot | None:
        if self.policy is None or not self.policy.should_track(decision):
            return None
        return snapshot_for_rollback(graph, state)

    @property
    def safety_blocked(self) -> bool:
        return self.safety_guard is not None and self.safety_guard.blocked

    def checkpoint_state(self, agents: Iterable[Any]) -> dict[str, Any] | None:
        """Serialize active watches, including the Agent identity they notify."""
        if not self.pending:
            return None
        if self.policy is None:
            raise ValueError("Cannot checkpoint pending rollback watches without a RollbackPolicy")

        agents_by_identity: dict[int, tuple[tuple[int, ...], Any]] = {}
        for path, agent in _agent_tree(agents):
            agents_by_identity.setdefault(id(agent), (path, agent))

        pending_payload: list[dict[str, Any]] = []
        for index, pending in enumerate(self.pending):
            agent_path: list[int] | None = None
            agent_class: str | None = None
            if pending.agent is not None:
                identity = agents_by_identity.get(id(pending.agent))
                if identity is None:
                    raise ValueError(
                        f"Cannot checkpoint rollback watch {index}: owning Agent is not attached to the runtime"
                    )
                path, agent = identity
                if self._agent_name(agent) != pending.agent_name:
                    raise ValueError(
                        f"Cannot checkpoint rollback watch {index}: owning Agent identity changed"
                    )
                agent_path = list(path)
                cls = type(agent)
                agent_class = f"{cls.__module__}.{cls.__qualname__}"

            pending_payload.append(
                {
                    "agent_path": agent_path,
                    "agent_name": pending.agent_name,
                    "agent_class": agent_class,
                    "action": pending.action,
                    "reason": pending.reason,
                    "payload": deepcopy(pending.payload),
                    "applied_step": pending.applied_step,
                    "deadline_step": pending.deadline_step,
                    "metric": pending.metric,
                    "baseline": pending.baseline,
                    "watch_mode": pending.watch_mode,
                    "magnitude_factor": pending.magnitude_factor,
                    "snapshot": {
                        "graph": pending.snapshot.graph.snapshot(),
                        "graph_state": pending.snapshot.graph.checkpoint_state(),
                        "state": pending.snapshot.state.to_dict(),
                        "learning_rate": pending.snapshot.learning_rate,
                    },
                }
            )

        payload = {
            "schema_version": 1,
            "policy": self.policy.to_dict(),
            "pending": pending_payload,
        }
        _validate_json_value(payload, "rollback_state")
        return payload

    def prepare_checkpoint_restore(
        self,
        payload: Any,
        agents: Iterable[Any],
        *,
        graph_loader: Callable[..., Graph],
        state_loader: Callable[[dict[str, Any]], TrainingState],
    ) -> list[PendingRollback]:
        """Validate and stage watch restoration without mutating this guard."""
        if payload is None:
            return []
        if not isinstance(payload, dict) or set(payload) != {"schema_version", "policy", "pending"}:
            raise ValueError("Resume failed: rollback_state has an invalid shape")
        if type(payload["schema_version"]) is not int or payload["schema_version"] != 1:
            raise ValueError("Resume failed: unsupported rollback_state schema")
        raw_pending = payload["pending"]
        if not isinstance(raw_pending, list):
            raise ValueError("Resume failed: rollback_state.pending must be a list")
        if not raw_pending:
            return []
        if self.policy is None:
            raise ValueError("Resume failed: pending rollback watches require a configured RollbackPolicy")
        try:
            saved_policy = RollbackPolicy.from_dict(payload["policy"])
            active_policy = RollbackPolicy.from_dict(self.policy)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"Resume failed: rollback policy is invalid: {exc}") from exc
        if saved_policy.to_dict() != active_policy.to_dict():
            raise ValueError("Resume failed: RollbackPolicy does not match pending rollback watches")

        agents_by_path = {path: agent for path, agent in _agent_tree(agents)}
        expected_fields = {
            "agent_path", "agent_name", "agent_class", "action", "reason", "payload",
            "applied_step", "deadline_step", "metric", "baseline", "watch_mode",
            "magnitude_factor", "snapshot",
        }
        restored: list[PendingRollback] = []
        for index, item in enumerate(raw_pending):
            prefix = f"Resume failed: rollback_state.pending[{index}]"
            if not isinstance(item, dict) or set(item) != expected_fields:
                raise ValueError(f"{prefix} has an invalid shape")

            agent_path_value = item["agent_path"]
            agent_class = item["agent_class"]
            agent: Any | None = None
            if agent_path_value is None:
                if agent_class is not None:
                    raise ValueError(f"{prefix} has an Agent class without an Agent path")
            else:
                if (
                    not isinstance(agent_path_value, list)
                    or not agent_path_value
                    or any(type(part) is not int or part < 0 for part in agent_path_value)
                    or not isinstance(agent_class, str)
                    or not agent_class
                ):
                    raise ValueError(f"{prefix} has an invalid Agent path or class")
                path = tuple(agent_path_value)
                agent = agents_by_path.get(path)
                if agent is None:
                    raise ValueError(f"{prefix} references a missing Agent at path {agent_path_value}")
                cls = type(agent)
                current_class = f"{cls.__module__}.{cls.__qualname__}"
                if (
                    self._agent_name(agent) != item["agent_name"]
                    or current_class != agent_class
                ):
                    raise ValueError(f"{prefix} Agent identity does not match the configured runtime")

            for field_name in ("agent_name", "action", "metric"):
                if not isinstance(item[field_name], str) or not item[field_name].strip():
                    raise ValueError(f"{prefix}.{field_name} must be a non-empty string")
            if not isinstance(item["reason"], str):
                raise ValueError(f"{prefix}.reason must be a string")
            if not isinstance(item["payload"], dict):
                raise ValueError(f"{prefix}.payload must be an object")
            _validate_json_value(item["payload"], f"rollback_state.pending[{index}].payload")
            applied_step = item["applied_step"]
            deadline_step = item["deadline_step"]
            if type(applied_step) is not int or applied_step < 0:
                raise ValueError(f"{prefix}.applied_step must be a non-negative integer")
            if type(deadline_step) is not int or deadline_step < applied_step:
                raise ValueError(f"{prefix}.deadline_step must be an integer no earlier than applied_step")
            if not _is_finite_number(item["baseline"]):
                raise ValueError(f"{prefix}.baseline must be finite")
            watch_mode = item["watch_mode"]
            if not isinstance(watch_mode, str) or watch_mode not in {"window", "magnitude", "persist"}:
                raise ValueError(f"{prefix}.watch_mode is unsupported")
            magnitude_factor = item["magnitude_factor"]
            if magnitude_factor is not None and not _is_finite_number(magnitude_factor):
                raise ValueError(f"{prefix}.magnitude_factor must be finite or null")
            if watch_mode == "magnitude" and magnitude_factor is None:
                raise ValueError(f"{prefix}.magnitude_factor is required for magnitude watches")

            snapshot_payload = item["snapshot"]
            if (
                not isinstance(snapshot_payload, dict)
                or set(snapshot_payload) != {"graph", "graph_state", "state", "learning_rate"}
                or not isinstance(snapshot_payload["graph"], dict)
                or not isinstance(snapshot_payload["state"], dict)
            ):
                raise ValueError(f"{prefix}.snapshot has an invalid shape")
            learning_rate = snapshot_payload["learning_rate"]
            if learning_rate is not None and not _is_finite_number(learning_rate):
                raise ValueError(f"{prefix}.snapshot.learning_rate must be finite or null")
            try:
                snapshot_graph = graph_loader(
                    deepcopy(snapshot_payload["graph"]),
                    graph_state=deepcopy(snapshot_payload["graph_state"]),
                )
                snapshot_state = state_loader(deepcopy(snapshot_payload["state"]))
            except (KeyError, TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f"{prefix}.snapshot cannot be restored: {exc}") from exc

            restored.append(
                PendingRollback(
                    agent_name=item["agent_name"],
                    action=item["action"],
                    reason=item["reason"],
                    payload=deepcopy(item["payload"]),
                    applied_step=applied_step,
                    deadline_step=deadline_step,
                    metric=item["metric"],
                    baseline=float(item["baseline"]),
                    snapshot=RollbackSnapshot(
                        graph=snapshot_graph,
                        state=snapshot_state,
                        learning_rate=(float(learning_rate) if learning_rate is not None else None),
                    ),
                    agent=agent,
                    watch_mode=watch_mode,
                    magnitude_factor=(float(magnitude_factor) if magnitude_factor is not None else None),
                )
            )
        return restored

    def track(
        self,
        agent: Any,
        decision: Any,
        graph: Graph,
        state: TrainingState,
        goal: Goal,
        event_log: EventLog,
        *,
        snapshot: RollbackSnapshot | None = None,
    ) -> None:
        if self.policy is None or not self.policy.should_track(decision):
            return
        rollback_snapshot = snapshot or snapshot_for_rollback(graph, state)
        metric_name = self.policy.metric_name(goal.primary_metric)
        baseline = state.metric(metric_name)
        if baseline is None:
            baseline = rollback_snapshot.state.metric(metric_name)
        if baseline is None:
            event_log.emit(
                "rollback_skipped",
                f"rollback tracking skipped for {self._agent_name(agent)}:{decision.action}",
                step=state.step,
                reason=f"metric {metric_name} is unavailable",
            )
            return

        pending = PendingRollback(
            agent_name=self._agent_name(agent),
            action=decision.action,
            reason=decision.reason,
            payload=dict(decision.payload),
            applied_step=state.step,
            deadline_step=state.step + self.policy.window_steps,
            metric=metric_name,
            baseline=float(baseline),
            snapshot=rollback_snapshot,
            agent=agent,
            timeline_id=state.timeline_id,
        )
        self.pending.append(pending)
        state.diagnostics["pending_rollbacks"] = len(self.pending)
        event_log.emit(
            "rollback_watch",
            f"watching {pending.agent_name}:{pending.action} for rollback",
            step=state.step,
            action=pending.action,
            metric=pending.metric,
            baseline=pending.baseline,
            deadline_step=pending.deadline_step,
        )

    def review(
        self,
        graph: Graph,
        state: TrainingState,
        goal: Goal,
        mutations: MutationHandler,
        event_log: EventLog,
    ) -> bool:
        """Review pending rollback items and trigger rollback if needed.

        W6 fix: all state mutations are now applied atomically.
        Previously, if restore() failed mid-way, state could be left
        inconsistent. Now restore() catches exceptions internally.

        After the initial window, watches may be promoted to ``persist`` or
        ``magnitude`` mode (see :class:`RollbackPolicy`) so delayed blow-ups
        are still caught instead of being permanently cleared.
        """
        self.pending[:] = self._keep_current_timeline_watches(self.pending, state, event_log)
        state.diagnostics["pending_rollbacks"] = len(self.pending)
        if self.policy is None or not self.pending:
            return False

        remaining: list[PendingRollback] = []
        for index, pending in enumerate(self.pending):
            mode = pending.watch_mode
            # Initial window: wait until the deadline before the first review.
            if mode == "window" and state.step < pending.deadline_step:
                remaining.append(pending)
                continue
            current = state.metric(pending.metric)
            if current is None:
                remaining.append(pending)
                continue

            current_value = float(current)
            if mode == "magnitude":
                factor = pending.magnitude_factor
                if factor is None:
                    factor = self.policy.magnitude_guard_factor or 10.0
                failed = self.policy.magnitude_failed(
                    baseline=pending.baseline,
                    current=current_value,
                    direction=goal.direction,
                    factor=float(factor),
                )
            else:
                failed = self.policy.failed(
                    baseline=pending.baseline,
                    current=current_value,
                    direction=goal.direction,
                )

            outcome = self.outcome_evaluator.evaluate(
                pending,
                current_value,
                state,
                direction=goal.direction,
            )
            if failed:
                outcome = replace(outcome, rolled_back=True)
                # Capture before restore(): the snapshot overwrites state.step.
                rolled_back_step = state.step if mode != "window" else pending.deadline_step
                status_before_restore = state.status
                restored_ok = self.restore(pending, graph, state, mutations)
                if not restored_ok:
                    remaining.append(pending)
                    remaining.extend(self.pending[index + 1 :])
                    self.pending[:] = remaining
                    state.diagnostics["pending_rollbacks"] = len(self.pending)
                    event_log.emit(
                        "rollback_restore_failed",
                        f"failed to restore snapshot for {pending.agent_name}:{pending.action}",
                        step=state.step,
                        action=pending.action,
                        metric=pending.metric,
                        baseline=pending.baseline,
                        current=current_value,
                        applied_step=pending.applied_step,
                        watch_mode=mode,
                        error=state.diagnostics.get("rollback_restore_error"),
                    )
                    return False
                # A restore creates a new timeline. Every watch was based on
                # observations from the replaced timeline and must be dropped.
                self.pending[:] = self._keep_current_timeline_watches(
                    [*remaining, *self.pending[index + 1 :]], state, event_log
                )
                # Window mode: resume from the deadline (legacy). Magnitude /
                # persist: stay on the step that detected the blow-up so the
                # outer loop does not appear to rewind.
                state.step = rolled_back_step
                state.status = (
                    status_before_restore
                    if status_before_restore in {"stopped", "stopped_by_operator", "max_steps_reached", "failed"}
                    else "running"
                )
                state.diagnostics["rollback"] = {
                    "agent": pending.agent_name,
                    "action": pending.action,
                    "applied_step": pending.applied_step,
                    "rolled_back_step": rolled_back_step,
                    "metric": pending.metric,
                    "baseline": pending.baseline,
                    "current": current_value,
                    "watch_mode": mode,
                }
                self._record_outcome(outcome, pending, state, event_log)
                state.diagnostics["pending_rollbacks"] = len(self.pending)
                event_log.emit(
                    "rollback",
                    f"rolled back {pending.agent_name}:{pending.action}",
                    step=state.step,
                    action=pending.action,
                    metric=pending.metric,
                    baseline=pending.baseline,
                    current=current_value,
                    applied_step=pending.applied_step,
                    watch_mode=mode,
                )
                return True

            if mode == "window":
                promoted = self._promote_after_window(
                    pending,
                    state=state,
                    current=current_value,
                    event_log=event_log,
                    outcome=outcome,
                )
                if promoted is not None:
                    remaining.append(promoted)
                continue

            # persist / magnitude: keep watching while the metric stays healthy.
            remaining.append(pending)

        self.pending[:] = remaining
        state.diagnostics["pending_rollbacks"] = len(self.pending)
        return False

    @staticmethod
    def _keep_current_timeline_watches(
        watches: list[PendingRollback],
        state: TrainingState,
        event_log: EventLog,
    ) -> list[PendingRollback]:
        current: list[PendingRollback] = []
        for pending in watches:
            if pending.timeline_id == state.timeline_id:
                current.append(pending)
                continue
            event_log.emit(
                "rollback_watch_discarded",
                f"discarded stale rollback watch for {pending.agent_name}:{pending.action}",
                step=state.step,
                action=pending.action,
                applied_step=pending.applied_step,
                watch_timeline_id=pending.timeline_id,
                current_timeline_id=state.timeline_id,
            )
        return current

    def _promote_after_window(
        self,
        pending: PendingRollback,
        *,
        state: TrainingState,
        current: float,
        event_log: EventLog,
        outcome: MutationOutcome,
    ) -> PendingRollback | None:
        """Clear, or promote a successful window watch to a longer-lived guard."""
        assert self.policy is not None
        self._record_outcome(outcome, pending, state, event_log)
        if self.policy.persist_watch:
            promoted = replace(pending, watch_mode="persist", deadline_step=state.step)
            event_log.emit(
                "rollback_persist_watch",
                f"continuing watch for {pending.agent_name}:{pending.action} after window",
                step=state.step,
                action=pending.action,
                metric=pending.metric,
                baseline=pending.baseline,
                current=current,
                applied_step=pending.applied_step,
            )
            return promoted
        if self.policy.magnitude_guard_factor is not None:
            promoted = replace(
                pending,
                watch_mode="magnitude",
                magnitude_factor=self.policy.magnitude_guard_factor,
                deadline_step=state.step,
            )
            event_log.emit(
                "rollback_magnitude_watch",
                f"magnitude guard armed for {pending.agent_name}:{pending.action}",
                step=state.step,
                action=pending.action,
                metric=pending.metric,
                baseline=pending.baseline,
                current=current,
                applied_step=pending.applied_step,
                magnitude_guard_factor=self.policy.magnitude_guard_factor,
            )
            return promoted
        event_log.emit(
            "rollback_cleared",
            f"kept {pending.agent_name}:{pending.action}",
            step=state.step,
            action=pending.action,
            metric=pending.metric,
            baseline=pending.baseline,
            current=current,
            applied_step=pending.applied_step,
        )
        return None

    def restore(
        self,
        pending: PendingRollback,
        graph: Graph,
        state: TrainingState,
        mutations: MutationHandler,
    ) -> bool:
        """Restore state from a rollback snapshot.

        Returns True on success. On failure the current graph/state are left
        intact, an error is recorded in diagnostics, and callers must not treat
        the intervention as rolled back.
        """
        try:
            mutations.require_recovered()
            restored_graph = pending.snapshot.graph.clone()
            restored_state = deepcopy(pending.snapshot.state)
            restored_state.coerce_layers()
            restored_state_fields = {
                "step": restored_state.step,
                "epoch": restored_state.epoch,
                "status": restored_state.status,
                "metrics": restored_state.metrics,
                "optimization": restored_state.optimization,
                "representation": restored_state.representation,
                "runtime": restored_state.runtime,
                "data": restored_state.data,
                "learning_rate": restored_state.learning_rate,
                "best_metric": restored_state.best_metric,
                "goal_progress": restored_state.goal_progress,
                "diagnostics": restored_state.diagnostics,
                "history": restored_state.history,
                "history_config": restored_state.history_config,
            }

            # Commit the backend change before publishing restored Python state.
            state.advance_timeline()
            if pending.snapshot.learning_rate is not None:
                scratch = MutationHandler(restored_graph.clone(), restored_state, mutations.backend)
                scratch.set_learning_rate(pending.snapshot.learning_rate)
            counts = state.diagnostics.get("intervention_counts", {})
            last_steps = state.diagnostics.get("intervention_last_steps", {})
            graph.nodes = restored_graph.nodes
            graph.edges = restored_graph.edges
            graph._outgoing.clear()
            graph._incoming.clear()
            graph.__post_init__()
            if hasattr(state, "__dict__"):
                state.__dict__.update(restored_state_fields)
            else:
                for attr, value in restored_state_fields.items():
                    setattr(state, attr, value)
            state.coerce_layers()
            state.diagnostics["intervention_counts"] = counts
            state.diagnostics["intervention_last_steps"] = last_steps
            if pending.snapshot.learning_rate is not None:
                mutations._record("set_learning_rate", ["optimizer.learning_rate"], value=pending.snapshot.learning_rate)
            state.diagnostics.pop("rollback_restore_error", None)
            return True
        except Exception as exc:  # noqa: BLE001
            state.diagnostics["rollback_restore_error"] = repr(exc)
            return False

    def _agent_name(self, agent: Any) -> str:
        return str(getattr(agent, "name", agent.__class__.__name__))

    def _record_outcome(
        self,
        outcome: MutationOutcome,
        pending: PendingRollback,
        state: TrainingState,
        event_log: EventLog,
    ) -> None:
        """Persist feedback in the runtime surface and notify the owning agent."""

        payload = outcome.to_dict()
        outcomes = list(state.diagnostics.get("mutation_outcomes", []))
        outcomes.append(payload)
        state.diagnostics["mutation_outcomes"] = outcomes[-100:]
        state.diagnostics["latest_mutation_outcome"] = payload
        if self.safety_guard is not None:
            decision = self.safety_guard.check(
                [MutationOutcome.from_dict(item) for item in state.diagnostics["mutation_outcomes"]]
            )
            state.diagnostics["rsi_safety"] = decision.to_dict()
            if not decision.allowed:
                event_log.emit(
                    "rsi_safety_blocked",
                    decision.reason,
                    step=state.step,
                    safety=decision.to_dict(),
                )
        event_log.emit(
            "mutation_outcome",
            f"{outcome.agent_name}:{outcome.action} outcome={outcome.category} "
            f"effect={outcome.causal_effect:.4g} confidence={outcome.confidence:.2f}",
            step=state.step,
            outcome=payload,
        )
        reflect = getattr(pending.agent, "reflect", None)
        if not callable(reflect):
            return
        try:
            reflect(outcome)
        except Exception as exc:  # noqa: BLE001
            event_log.emit(
                "agent_reflect_error",
                f"{outcome.agent_name} failed during outcome reflection",
                step=state.step,
                exception=repr(exc),
                outcome_id=outcome.outcome_id,
            )
