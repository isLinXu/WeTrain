"""Multi-agent coordination sub-package.

Decomposed into:
- ``types``: intent/conflict/deferral/result dataclasses, defaults, normalizers
- ``strategies``: :class:`CoordinationStrategy` and built-in strategies
- ``resolution``: strategy isolation, validation, and hierarchical resource exclusivity
- ``coordinator``: :class:`RuntimeBlackboard` and :class:`RuntimeAgentCoordinator`
"""

from __future__ import annotations

from .coordinator import RuntimeAgentCoordinator, RuntimeBlackboard
from .strategies import (
    CoordinationStrategy,
    DeferLowPriorityStrategy,
    MergeSameActionStrategy,
    PriorityWinsStrategy,
)
from .types import (
    PRIORITY_BY_ACTION,
    RESOURCE_BY_ACTION,
    CoordinationResolution,
    RuntimeAgentIntent,
    RuntimeConflict,
    RuntimeCoordinationResult,
    RuntimeDeferral,
    load_coordination_config,
    normalize_priority,
    overlapping_resource_scope,
)

__all__ = [
    "CoordinationResolution",
    "CoordinationStrategy",
    "DeferLowPriorityStrategy",
    "MergeSameActionStrategy",
    "PRIORITY_BY_ACTION",
    "PriorityWinsStrategy",
    "RESOURCE_BY_ACTION",
    "RuntimeAgentCoordinator",
    "RuntimeAgentIntent",
    "RuntimeBlackboard",
    "RuntimeConflict",
    "RuntimeCoordinationResult",
    "RuntimeDeferral",
    "load_coordination_config",
    "normalize_priority",
    "overlapping_resource_scope",
]
