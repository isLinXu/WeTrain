"""Compatibility re-export shim for wetrain.orchestration.agent_orchestrator."""

from __future__ import annotations

from .ops._deprecation import warn_flat_shim_import as _warn_flat_shim_import
from .orchestration.agent_orchestrator import (
    AgentOrchestrator,
    AgentRuntimeServices,
)

__all__ = [
    "AgentOrchestrator",
    "AgentRuntimeServices",
]

_warn_flat_shim_import("wetrain.agent_orchestrator", "wetrain.orchestration.agent_orchestrator")
del _warn_flat_shim_import
