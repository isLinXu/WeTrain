"""Compatibility re-export shim for wetrain.torch.data_state."""

from __future__ import annotations

from .ops._deprecation import warn_flat_shim_import as _warn_flat_shim_import
from .torch.data_state import (
    DataStateProvider,
    GeneratorStateBundle,
)

__all__ = [
    "DataStateProvider",
    "GeneratorStateBundle",
]

_warn_flat_shim_import("wetrain.data_state", "wetrain.torch.data_state")
del _warn_flat_shim_import
