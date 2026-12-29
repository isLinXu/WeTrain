"""Compatibility re-export shim for wetrain.governance.capabilities."""

from __future__ import annotations

from .governance.capabilities import (
    ActionCapability,
    BackendCapabilities,
    DataWeightsBinding,
    LearningRateBinding,
    NativeActionBinding,
    NativeControlBinding,
    UnsupportedActionError,
)
from .ops._deprecation import warn_flat_shim_import as _warn_flat_shim_import

__all__ = [
    "ActionCapability",
    "BackendCapabilities",
    "DataWeightsBinding",
    "LearningRateBinding",
    "NativeActionBinding",
    "NativeControlBinding",
    "UnsupportedActionError",
]

_warn_flat_shim_import("wetrain.capabilities", "wetrain.governance.capabilities")
del _warn_flat_shim_import
