"""Compatibility re-export shim for wetrain.torch.torch_distributed."""

from __future__ import annotations

from .ops._deprecation import warn_flat_shim_import as _warn_flat_shim_import
from .torch.torch_distributed import (
    TorchDistributedMixin,
    TorchDistributedTransport,
    _default_loopback_interface,
)

__all__ = [
    "TorchDistributedMixin",
    "TorchDistributedTransport",
    "_default_loopback_interface",
]

_warn_flat_shim_import("wetrain.torch_distributed", "wetrain.torch.torch_distributed")
del _warn_flat_shim_import
