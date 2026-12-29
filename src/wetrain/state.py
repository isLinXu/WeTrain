"""Compatibility re-export shim for wetrain.core.state."""

from __future__ import annotations

from .core.state import (
    CategoricalHistoryPoint,
    HistoryPoint,
    Numeric,
    StateHistoryConfig,
    TrainingState,
)
from .ops._deprecation import warn_flat_shim_import as _warn_flat_shim_import

__all__ = [
    "CategoricalHistoryPoint",
    "HistoryPoint",
    "Numeric",
    "StateHistoryConfig",
    "TrainingState",
]

_warn_flat_shim_import("wetrain.state", "wetrain.core.state")
del _warn_flat_shim_import
