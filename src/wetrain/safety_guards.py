"""Compatibility re-export shim for wetrain.governance.safety_guards."""

from __future__ import annotations

from .governance.safety_guards import (
    GradientExplosionGuard,
    GradientHealthAgent,
    LossSpikeRollbackAgent,
)
from .ops._deprecation import warn_flat_shim_import as _warn_flat_shim_import

__all__ = [
    "GradientHealthAgent",
    "GradientExplosionGuard",
    "LossSpikeRollbackAgent",
]

_warn_flat_shim_import("wetrain.safety_guards", "wetrain.governance.safety_guards")
del _warn_flat_shim_import
