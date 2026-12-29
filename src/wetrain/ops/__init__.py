"""Operational tooling: readiness, execution specs, search, tracking, objectives, and LR helpers."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .adapters import AdapterSpec, LoRALinear
    from .learning_rate import normalize_learning_rate, set_group_learning_rates
    from .multi_objective import MultiObjectiveOptimizer, MultiObjectiveResult, ObjectiveSpec, ScalarizationStrategy
    from .readiness import ProductionReadinessChecker, ProductionReadinessIssue, ProductionReadinessReport
    from .search import SearchProposal, SearchResult, SearchSpace, run_spec_search
    from .spec_runner import experiment_from_spec, run_spec
    from .specs import TorchExecutionSpec
    from .tracking import BaseTracker, SwanLabTracker, TensorBoardTracker, TrackerHub, WandBTracker

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "AdapterSpec": (".adapters", "AdapterSpec"),
    "LoRALinear": (".adapters", "LoRALinear"),
    "normalize_learning_rate": (".learning_rate", "normalize_learning_rate"),
    "set_group_learning_rates": (".learning_rate", "set_group_learning_rates"),
    "ProductionReadinessChecker": (".readiness", "ProductionReadinessChecker"),
    "ProductionReadinessIssue": (".readiness", "ProductionReadinessIssue"),
    "ProductionReadinessReport": (".readiness", "ProductionReadinessReport"),
    "SearchProposal": (".search", "SearchProposal"),
    "SearchResult": (".search", "SearchResult"),
    "SearchSpace": (".search", "SearchSpace"),
    "run_spec_search": (".search", "run_spec_search"),
    "experiment_from_spec": (".spec_runner", "experiment_from_spec"),
    "run_spec": (".spec_runner", "run_spec"),
    "TorchExecutionSpec": (".specs", "TorchExecutionSpec"),
    "ObjectiveSpec": (".multi_objective", "ObjectiveSpec"),
    "ScalarizationStrategy": (".multi_objective", "ScalarizationStrategy"),
    "MultiObjectiveResult": (".multi_objective", "MultiObjectiveResult"),
    "MultiObjectiveOptimizer": (".multi_objective", "MultiObjectiveOptimizer"),
    "BaseTracker": (".tracking", "BaseTracker"),
    "WandBTracker": (".tracking", "WandBTracker"),
    "SwanLabTracker": (".tracking", "SwanLabTracker"),
    "TensorBoardTracker": (".tracking", "TensorBoardTracker"),
    "TrackerHub": (".tracking", "TrackerHub"),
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
