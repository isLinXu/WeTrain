"""Compatibility re-export shim for wetrain.governance.safety_policies."""

from __future__ import annotations

from .governance.safety_policies import (
    EarlyStoppingAgent,
    PlateauLRDecayAgent,
    WarmupLRAgent,
)
from .ops._deprecation import warn_flat_shim_import as _warn_flat_shim_import

__all__ = [
    "WarmupLRAgent",
    "EarlyStoppingAgent",
    "PlateauLRDecayAgent",
]

_warn_flat_shim_import("wetrain.safety_policies", "wetrain.governance.safety_policies")
del _warn_flat_shim_import
