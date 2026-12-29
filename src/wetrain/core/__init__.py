"""Core runtime, experiment builder, training loop, bridge, state, graph, and events."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .bridge import BridgeStepResult, GenericTrainingBridge
    from .callback import Callback, CallbackContext, CallbackHook, CallbackList
    from .events import Event, EventLog, EventLogConfig
    from .experiment import Experiment
    from .goal import Goal
    from .graph import Graph, GraphEdge, GraphNode
    from .runtime import Runtime
    from .runtime_types import RuntimeContext, RuntimeResult
    from .state import StateHistoryConfig, TrainingState
    from .training_loop import TrainingLoop

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "BridgeStepResult": (".bridge", "BridgeStepResult"),
    "GenericTrainingBridge": (".bridge", "GenericTrainingBridge"),
    "Callback": (".callback", "Callback"),
    "CallbackContext": (".callback", "CallbackContext"),
    "CallbackHook": (".callback", "CallbackHook"),
    "CallbackList": (".callback", "CallbackList"),
    "Event": (".events", "Event"),
    "EventLog": (".events", "EventLog"),
    "EventLogConfig": (".events", "EventLogConfig"),
    "Experiment": (".experiment", "Experiment"),
    "Goal": (".goal", "Goal"),
    "Graph": (".graph", "Graph"),
    "GraphEdge": (".graph", "GraphEdge"),
    "GraphNode": (".graph", "GraphNode"),
    "Runtime": (".runtime", "Runtime"),
    "RuntimeContext": (".runtime_types", "RuntimeContext"),
    "RuntimeResult": (".runtime_types", "RuntimeResult"),
    "StateHistoryConfig": (".state", "StateHistoryConfig"),
    "TrainingState": (".state", "TrainingState"),
    "TrainingLoop": (".training_loop", "TrainingLoop"),
}

__all__ = sorted(_LAZY_EXPORTS)


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr = target
    value = getattr(import_module(mod_name, __name__), attr)
    globals()[name] = value
    return value
