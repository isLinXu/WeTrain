from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from typing import Any, cast

from ..core.events import EventLog
from ..core.goal import Goal
from ..core.graph import Graph
from ..core.state import TrainingState
from ..memory.reporting import RunReport
from .action_contract import AGENT_FORWARDED_METHODS


def _same_typed_value(left: Any, right: Any) -> bool:
    """Compare decision payloads without Python's bool/int equality shortcut."""
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(_same_typed_value(left[key], right[key]) for key in left)
    if isinstance(left, list):
        return len(left) == len(right) and all(
            _same_typed_value(a, b) for a, b in zip(left, right, strict=False)
        )
    return bool(left == right)


class RuntimeMutationProvider:
    """Runtime-backed provider passed to agents instead of the full Runtime."""

    def __init__(self, runtime: Any) -> None:
        self._runtime = runtime

    @property
    def graph(self) -> Graph:
        """Return an isolated graph view; writes must use governed methods."""
        return cast(Graph, self._runtime.graph).clone()

    @property
    def state(self) -> TrainingState:
        """Return a detached state snapshot; state changes use narrow methods."""
        return deepcopy(cast(TrainingState, self._runtime.state))

    @property
    def event_log(self) -> EventLog:
        source = cast(EventLog, self._runtime.event_log)
        return EventLog(
            events=deepcopy(source.events),
            config=deepcopy(source.config),
            dropped_events=source.dropped_events,
            total_events=source.total_events,
        )

    @property
    def goal(self) -> Goal:
        return deepcopy(cast(Goal, self._runtime.goal))

    @property
    def report(self) -> RunReport | None:
        return deepcopy(cast(RunReport | None, self._runtime.report))

    def set_report(self, value: RunReport) -> None:
        """Set a report from the governed ``record_report`` action surface."""
        self._runtime.report = deepcopy(value)

    def learning_rate(self) -> float | None:
        return cast(float | None, self._runtime.learning_rate())

    def set_learning_rate(self, value: float) -> None:
        self._runtime.mutations.set_learning_rate(value)

    def switch_optimizer(
        self,
        optimizer_name: str,
        *,
        learning_rate: float | None = None,
        **optimizer_kwargs: Any,
    ) -> str:
        return cast(str, self._runtime.mutations.switch_optimizer(
            optimizer_name,
            learning_rate=learning_rate,
            **optimizer_kwargs,
        ))

    def set_scheduler_gamma(self, gamma: float) -> float:
        return cast(float, self._runtime.mutations.set_scheduler_gamma(gamma))

    def freeze_modules(self, module_names: list[str]) -> list[str]:
        return cast(list[str], self._runtime.mutations.freeze_modules(module_names))

    def unfreeze_modules(self, module_names: list[str]) -> list[str]:
        return cast(list[str], self._runtime.mutations.unfreeze_modules(module_names))

    def inject_adapters(self, module_names: list[str], rank: int = 2, alpha: float = 1.0) -> list[str]:
        return cast(list[str], self._runtime.mutations.inject_adapters(module_names, rank=rank, alpha=alpha))

    def remove_adapters(self, module_names: list[str]) -> list[str]:
        return cast(list[str], self._runtime.mutations.remove_adapters(module_names))

    def set_data_curriculum(self, *, difficulty_scale: float) -> float:
        return cast(float, self._runtime.mutations.set_data_curriculum(difficulty_scale=difficulty_scale))

    def set_hard_sample_weight(self, weight: float) -> float:
        return cast(float, self._runtime.mutations.set_hard_sample_weight(weight))

    def set_max_grad_norm(self, value: float) -> float:
        return cast(float, self._runtime.mutations.set_max_grad_norm(value))

    def set_kl_coefficient(self, value: float) -> float:
        return cast(float, self._runtime.mutations.set_kl_coefficient(value))

    def set_entropy_coefficient(self, value: float) -> float:
        return cast(float, self._runtime.mutations.set_entropy_coefficient(value))

    def set_data_weights(self, weights: dict[str, float]) -> dict[str, float]:
        return cast(dict[str, float], self._runtime.mutations.set_data_weights(weights))

    def apply_native_action_for(self, action: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Internal bridge from the action-bound view to the governed handler."""
        return cast(dict[str, Any], self._runtime.mutations.apply_native_action(action, payload))

    def restore_latest_checkpoint(self) -> bool:
        self._runtime.mutations._authorize("restore_checkpoint", {})
        return cast(bool, self._runtime.restore_latest_checkpoint())

    def persist_memory(self) -> None:
        capabilities = self._runtime.mutations.capabilities()
        if capabilities is not None:
            capabilities.require("persist_memory")
        self._runtime.persist_memory()


class AgentMutationView:
    """Per-apply facade that keeps Runtime state writes behind narrow methods."""

    __slots__ = (
        "__provider", "__state", "__goal", "__event_log", "__action", "__agent_name",
        "__decision_payload", "__active",
    )

    _FORWARDED_METHODS = AGENT_FORWARDED_METHODS
    _PROTECTED_DIAGNOSTICS = frozenset(
        {
            "agent_states",
            "early_stop",
            "early_stopped",
            "early_stop_reason",
            "halt_reason",
            "halt_source_agent",
            "mutation_recovery_required",
            "operator_stop",
            "should_stop",
        }
    )
    _CONTROL_DIAGNOSTICS = frozenset(
        {"halt_reason", "halt_source_agent", "mutation_recovery_required", "should_stop"}
    )

    def __init__(
        self,
        provider: Any,
        *,
        state: TrainingState,
        goal: Goal,
        event_log: EventLog,
        action: str,
        agent_name: str,
        decision_payload: Mapping[str, Any],
    ) -> None:
        self.__provider = provider
        self.__state = state
        self.__goal = goal
        self.__event_log = event_log
        self.__action = action
        self.__agent_name = agent_name
        self.__decision_payload = deepcopy(dict(decision_payload))
        self.__active = True

    @property
    def graph(self) -> Graph:
        graph = getattr(self.__provider, "graph", None)
        return cast(Graph, graph.clone() if isinstance(graph, Graph) else deepcopy(graph))

    @property
    def state(self) -> TrainingState:
        return deepcopy(self.__state)

    @property
    def event_log(self) -> EventLog:
        return EventLog(
            events=deepcopy(self.__event_log.events),
            config=deepcopy(self.__event_log.config),
            dropped_events=self.__event_log.dropped_events,
            total_events=self.__event_log.total_events,
        )

    @property
    def goal(self) -> Goal:
        return deepcopy(self.__goal)

    @property
    def report(self) -> RunReport | None:
        return deepcopy(getattr(self.__provider, "report", None))

    def set_report(self, value: RunReport) -> None:
        self._require_action("record_report")
        if not isinstance(value, RunReport):
            raise TypeError("report must be a RunReport")
        from ..memory.reporting import build_report

        expected = build_report(self.__state, self.__event_log, self.__goal.primary_metric)
        if value != expected:
            raise ValueError("report must reflect the current runtime state")
        setter = getattr(self.__provider, "set_report", None)
        if not callable(setter):
            raise RuntimeError("The active runtime does not expose report recording")
        setter(value)

    def set_diagnostic(self, name: str, value: Any) -> None:
        """Record non-control telemetry without exposing the mutable state."""
        self._require_active_apply()
        if not isinstance(name, str) or not name or name in self._PROTECTED_DIAGNOSTICS or name.startswith("halt_"):
            raise ValueError(f"diagnostic key is reserved for the runtime: {name!r}")
        self.__state.diagnostics[name] = deepcopy(value)

    def set_agent_lifecycle(self, value: dict[str, Any]) -> None:
        """Publish only this agent's lifecycle entry to structured diagnostics."""
        self._require_active_apply()
        current = dict(self.__state.diagnostics.get("agent_states", {}))
        current[self.__agent_name] = deepcopy(value)
        self.__state.diagnostics["agent_states"] = current

    def request_stop(
        self,
        reason: str,
        *,
        status: str = "stopped",
        diagnostics: dict[str, Any] | None = None,
    ) -> None:
        """Request a terminal transition only under an approved stop action."""
        self._require_action("stop_training", "early_stop")
        if status not in {"max_steps_reached", "stopped", "stopped_by_operator"}:
            raise ValueError(f"unsupported stop status: {status!r}")
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("stop reason must be a non-empty string")
        updates = diagnostics or {}
        if any(
            not isinstance(key, str) or not key or key in self._CONTROL_DIAGNOSTICS or key.startswith("halt_")
            for key in updates
        ):
            raise ValueError("stop diagnostics contain a runtime-reserved key")
        self.__state.status = status
        if status == "max_steps_reached":
            self.__state.diagnostics["early_stopped"] = True
            self.__state.diagnostics["early_stop_reason"] = reason
        elif status == "stopped_by_operator":
            self.__state.diagnostics["operator_stop"] = reason
        for key, value in updates.items():
            self.__state.diagnostics[key] = deepcopy(value)

    def mark_recovered(self) -> None:
        """Return to running only as part of an approved checkpoint restore."""
        self._require_action("restore_checkpoint")
        self.__state.status = "running"

    def apply_native_action(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Apply the current decision through its declared native-action binding."""
        self._require_active_apply()
        if not isinstance(payload, Mapping):
            raise TypeError("native action payload must be an object")
        if not _same_typed_value(dict(payload), self.__decision_payload):
            raise ValueError("native action payload must match the approved decision payload")
        method = getattr(self.__provider, "apply_native_action_for", None)
        if not callable(method):
            raise RuntimeError("The active runtime does not expose governed native actions")
        return cast(dict[str, Any], method(self.__action, payload))

    def close(self) -> None:
        """Invalidate the per-apply facade so retained references cannot mutate later."""
        self.__active = False

    def _require_active_apply(self) -> None:
        if not self.__active or not self.__action:
            raise RuntimeError("state updates are available only while applying an approved action")

    def _require_action(self, *actions: str) -> None:
        from .policy import canonical_action

        self._require_active_apply()
        if canonical_action(self.__action) not in {canonical_action(action) for action in actions}:
            raise RuntimeError(f"{self.__action!r} action is not authorized for this state update")

    def __getattr__(self, name: str) -> Any:
        if name in self._FORWARDED_METHODS:
            method = getattr(self.__provider, name, None)
            if callable(method):
                def guarded(*args: Any, **kwargs: Any) -> Any:
                    self._require_active_apply()
                    return method(*args, **kwargs)

                return guarded
        raise AttributeError(name)
