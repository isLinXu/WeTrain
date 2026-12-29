"""Compatibility re-export shim for wetrain.orchestration.orchestrator_decide."""

from __future__ import annotations

from .ops._deprecation import warn_flat_shim_import as _warn_flat_shim_import
from .orchestration.orchestrator_decide import (
    DecideMixin,
)

__all__ = [
    "DecideMixin",
]

_warn_flat_shim_import("wetrain.orchestrator_decide", "wetrain.orchestration.orchestrator_decide")
del _warn_flat_shim_import
