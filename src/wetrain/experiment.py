"""Compatibility re-export shim for wetrain.core.experiment."""

from __future__ import annotations

from .core.experiment import (
    Experiment,
)
from .ops._deprecation import warn_flat_shim_import as _warn_flat_shim_import

__all__ = [
    "Experiment",
]

_warn_flat_shim_import("wetrain.experiment", "wetrain.core.experiment")
del _warn_flat_shim_import
