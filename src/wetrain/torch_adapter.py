"""Compatibility re-export shim for wetrain.torch.torch_adapter."""

from __future__ import annotations

from .ops._deprecation import warn_flat_shim_import as _warn_flat_shim_import
from .torch.torch_adapter import (
    TorchComponents,
    TorchRuntimeAdapter,
)

__all__ = [
    "TorchComponents",
    "TorchRuntimeAdapter",
]

_warn_flat_shim_import("wetrain.torch_adapter", "wetrain.torch.torch_adapter")
del _warn_flat_shim_import
