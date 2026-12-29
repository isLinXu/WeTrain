"""Compatibility re-export shim for wetrain.torch.torch_utils."""

from __future__ import annotations

from .ops._deprecation import warn_flat_shim_import as _warn_flat_shim_import
from .torch.torch_utils import (
    SampleWeightFn,
    _activation_mean,
    _batch_size,
    _clip_gradient_norm,
    _coerce_loss_strategy,
    _export_optimizer_kwargs,
    _gradient_norm,
    _move_batch_to_device,
    _parameter_norm,
    _serialize_torch_value,
    _tensor_l2_norm,
    maybe_wrap_distributed_dataloader,
)

__all__ = [
    "SampleWeightFn",
    "_activation_mean",
    "_batch_size",
    "_clip_gradient_norm",
    "_coerce_loss_strategy",
    "_export_optimizer_kwargs",
    "_gradient_norm",
    "_move_batch_to_device",
    "_parameter_norm",
    "_serialize_torch_value",
    "_tensor_l2_norm",
    "maybe_wrap_distributed_dataloader",
]

_warn_flat_shim_import("wetrain.torch_utils", "wetrain.torch.torch_utils")
del _warn_flat_shim_import
