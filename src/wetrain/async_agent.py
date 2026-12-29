"""Compatibility re-export shim for wetrain.orchestration.async_agent."""

from __future__ import annotations

from .ops._deprecation import warn_flat_shim_import as _warn_flat_shim_import
from .orchestration.async_agent import (
    AsyncAgentConfig,
    AsyncAgentOutcome,
    AsyncAgentStats,
    AsyncAgentSubmission,
    AsyncAgentTask,
    AsyncAgentWorker,
    _clone_graph,
)

__all__ = [
    "AsyncAgentConfig",
    "AsyncAgentOutcome",
    "AsyncAgentStats",
    "AsyncAgentSubmission",
    "AsyncAgentTask",
    "AsyncAgentWorker",
    "_clone_graph",
]

_warn_flat_shim_import("wetrain.async_agent", "wetrain.orchestration.async_agent")
del _warn_flat_shim_import
