"""Compatibility re-export shim for wetrain.orchestration.coordination."""

from __future__ import annotations

from .ops._deprecation import warn_flat_shim_import as _warn_flat_shim_import
from .orchestration.coordination import (
    PRIORITY_BY_ACTION,
    RESOURCE_BY_ACTION,
    CoordinationResolution,
    CoordinationStrategy,
    DeferLowPriorityStrategy,
    MergeSameActionStrategy,
    PriorityWinsStrategy,
    RuntimeAgentCoordinator,
    RuntimeAgentIntent,
    RuntimeBlackboard,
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

_warn_flat_shim_import("wetrain.coordination", "wetrain.orchestration.coordination")
del _warn_flat_shim_import
