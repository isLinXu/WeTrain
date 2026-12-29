"""Compatibility re-export shim for wetrain.governance.rollback_guard."""

from __future__ import annotations

from .governance.rollback_guard import (
    RollbackGuard,
)
from .ops._deprecation import warn_flat_shim_import as _warn_flat_shim_import

__all__ = [
    "RollbackGuard",
]

_warn_flat_shim_import("wetrain.rollback_guard", "wetrain.governance.rollback_guard")
del _warn_flat_shim_import
