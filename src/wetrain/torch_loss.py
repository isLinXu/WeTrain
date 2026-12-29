"""Compatibility re-export shim for wetrain.torch.torch_loss."""

from __future__ import annotations

from .ops._deprecation import warn_flat_shim_import as _warn_flat_shim_import
from .torch.torch_loss import (
    TorchLossMixin,
)

__all__ = [
    "TorchLossMixin",
]

_warn_flat_shim_import("wetrain.torch_loss", "wetrain.torch.torch_loss")
del _warn_flat_shim_import
