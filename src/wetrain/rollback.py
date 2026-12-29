"""Compatibility re-export shim for wetrain.governance.rollback."""

from __future__ import annotations

from .governance.rollback import (
    PendingRollback,
    RollbackPolicy,
    RollbackSnapshot,
    clone_graph,
    snapshot_for_rollback,
)
from .ops._deprecation import warn_flat_shim_import as _warn_flat_shim_import

__all__ = [
    "RollbackPolicy",
    "RollbackSnapshot",
    "PendingRollback",
    "snapshot_for_rollback",
    "clone_graph",
]

_warn_flat_shim_import("wetrain.rollback", "wetrain.governance.rollback")
del _warn_flat_shim_import
