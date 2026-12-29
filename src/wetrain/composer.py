"""Compatibility re-export shim for wetrain.orchestration.composer."""

from __future__ import annotations

from .ops._deprecation import warn_flat_shim_import as _warn_flat_shim_import
from .orchestration.composer import (
    AgentComposer,
    AgentRecommendation,
)

__all__ = [
    "AgentComposer",
    "AgentRecommendation",
]

_warn_flat_shim_import("wetrain.composer", "wetrain.orchestration.composer")
del _warn_flat_shim_import
