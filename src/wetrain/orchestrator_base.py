"""Compatibility re-export shim for wetrain.orchestration.orchestrator_base."""

from __future__ import annotations

from .ops._deprecation import warn_flat_shim_import as _warn_flat_shim_import
from .orchestration.orchestrator_base import (
    AgentRuntimeServices,
    OrchestratorContext,
)

__all__ = [
    "AgentRuntimeServices",
    "OrchestratorContext",
]

_warn_flat_shim_import("wetrain.orchestrator_base", "wetrain.orchestration.orchestrator_base")
del _warn_flat_shim_import
