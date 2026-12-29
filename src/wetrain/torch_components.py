"""Compatibility re-export shim for wetrain.torch.torch_components."""

from __future__ import annotations

from .ops._deprecation import warn_flat_shim_import as _warn_flat_shim_import
from .torch.torch_components import (
    TorchComponents,
)

__all__ = [
    "TorchComponents",
]

_warn_flat_shim_import("wetrain.torch_components", "wetrain.torch.torch_components")
del _warn_flat_shim_import
