"""Compatibility re-export shim for wetrain.torch.torch_mutations."""

from __future__ import annotations

from .ops._deprecation import warn_flat_shim_import as _warn_flat_shim_import
from .torch.torch_mutations import (
    TorchMutationMixin,
    optimizer_constructor_defaults,
)

__all__ = [
    "TorchMutationMixin",
    "optimizer_constructor_defaults",
]

_warn_flat_shim_import("wetrain.torch_mutations", "wetrain.torch.torch_mutations")
del _warn_flat_shim_import
