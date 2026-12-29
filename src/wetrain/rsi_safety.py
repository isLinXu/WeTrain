"""Compatibility re-export shim for wetrain.governance.rsi_safety."""

from __future__ import annotations

from .governance.rsi_safety import (
    RSISafetyGuard,
    SafetyDecision,
)
from .ops._deprecation import warn_flat_shim_import as _warn_flat_shim_import

__all__ = [
    "SafetyDecision",
    "RSISafetyGuard",
]

_warn_flat_shim_import("wetrain.rsi_safety", "wetrain.governance.rsi_safety")
del _warn_flat_shim_import
