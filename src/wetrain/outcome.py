"""Compatibility re-export shim for wetrain.memory.outcome."""

from __future__ import annotations

from .memory.outcome import (
    MutationOutcome,
    OutcomeEvaluator,
)
from .ops._deprecation import warn_flat_shim_import as _warn_flat_shim_import

__all__ = [
    "MutationOutcome",
    "OutcomeEvaluator",
]

_warn_flat_shim_import("wetrain.outcome", "wetrain.memory.outcome")
del _warn_flat_shim_import
