"""Compatibility re-export shim for wetrain.governance.mutation_handler."""

from __future__ import annotations

from .governance.mutation_handler import (
    MutationHandler,
    MutationResult,
)
from .ops._deprecation import warn_flat_shim_import as _warn_flat_shim_import

__all__ = [
    "MutationHandler",
    "MutationResult",
]

_warn_flat_shim_import("wetrain.mutation_handler", "wetrain.governance.mutation_handler")
del _warn_flat_shim_import
