"""Compatibility re-export shim for wetrain.orchestration.planner."""

from __future__ import annotations

from .ops._deprecation import warn_flat_shim_import as _warn_flat_shim_import
from .orchestration.planner import (
    AgentCoordinator,
    AgentPlan,
    AgentPlanBundle,
    AgentPlanner,
    AgentProposal,
)

__all__ = [
    "AgentCoordinator",
    "AgentPlan",
    "AgentPlanBundle",
    "AgentPlanner",
    "AgentProposal",
]

_warn_flat_shim_import("wetrain.planner", "wetrain.orchestration.planner")
del _warn_flat_shim_import
