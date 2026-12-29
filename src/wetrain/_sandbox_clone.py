"""Compatibility re-export shim for wetrain.governance._sandbox_clone."""

from __future__ import annotations

from .governance._sandbox_clone import (
    _RECORDS,
    CloneFactories,
    SandboxCloneError,
    StateCloner,
    _atomic,
    _attributes,
    _mutable_ids,
)
from .ops._deprecation import warn_flat_shim_import as _warn_flat_shim_import

__all__ = [
    "CloneFactories",
    "SandboxCloneError",
    "StateCloner",
    "_RECORDS",
    "_atomic",
    "_attributes",
    "_mutable_ids",
]

_warn_flat_shim_import("wetrain._sandbox_clone", "wetrain.governance._sandbox_clone")
del _warn_flat_shim_import
