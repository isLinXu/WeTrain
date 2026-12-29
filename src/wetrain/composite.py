"""Compatibility re-export shim for wetrain.orchestration.composite."""

from __future__ import annotations

from .ops._deprecation import warn_flat_shim_import as _warn_flat_shim_import
from .orchestration.composite import (
    ChainedAgent,
    CompositeAgent,
    _expand_agent_decision,
)

__all__ = [
    "ChainedAgent",
    "CompositeAgent",
    "_expand_agent_decision",
]

_warn_flat_shim_import("wetrain.composite", "wetrain.orchestration.composite")
del _warn_flat_shim_import
