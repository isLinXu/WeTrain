"""Compatibility re-export shim for wetrain.torch.torch_checkpoint."""

from __future__ import annotations

from .ops._deprecation import warn_flat_shim_import as _warn_flat_shim_import
from .torch.torch_checkpoint import (
    native_contract,
    restore_native_contract,
    type_name,
)

__all__ = [
    "native_contract",
    "restore_native_contract",
    "type_name",
]

_warn_flat_shim_import("wetrain.torch_checkpoint", "wetrain.torch.torch_checkpoint")
del _warn_flat_shim_import
