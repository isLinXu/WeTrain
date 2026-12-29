"""Compatibility re-export shim for wetrain.torch.torch_loss_codec."""

from __future__ import annotations

from .ops._deprecation import warn_flat_shim_import as _warn_flat_shim_import
from .torch.torch_loss_codec import (
    TorchLossCodec,
    TorchLossCodecRegistry,
    loss_codec_config,
    qualified_loss_type,
    required_loss_codec_ids,
    validate_loss_spec_codec,
    validate_rebuilt_loss,
)

__all__ = [
    "TorchLossCodec",
    "TorchLossCodecRegistry",
    "loss_codec_config",
    "qualified_loss_type",
    "required_loss_codec_ids",
    "validate_loss_spec_codec",
    "validate_rebuilt_loss",
]

_warn_flat_shim_import("wetrain.torch_loss_codec", "wetrain.torch.torch_loss_codec")
del _warn_flat_shim_import
