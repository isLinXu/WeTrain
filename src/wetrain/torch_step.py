"""Compatibility re-export shim for wetrain.torch.torch_step."""

from __future__ import annotations

from .ops._deprecation import warn_flat_shim_import as _warn_flat_shim_import
from .torch.torch_step import (
    TorchStepMixin,
)

__all__ = [
    "TorchStepMixin",
]

_warn_flat_shim_import("wetrain.torch_step", "wetrain.torch.torch_step")
del _warn_flat_shim_import
