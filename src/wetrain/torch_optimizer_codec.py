"""Compatibility re-export shim for wetrain.torch.torch_optimizer_codec."""

from __future__ import annotations

from .ops._deprecation import warn_flat_shim_import as _warn_flat_shim_import
from .torch.torch_optimizer_codec import (
    TorchOptimizerCodec,
    TorchOptimizerCodecRegistry,
    optimizer_codec_config,
    optimizer_parameter_groups,
    qualified_optimizer_type,
    required_optimizer_codec_ids,
    validate_optimizer_spec_codec,
)

__all__ = [
    "TorchOptimizerCodec",
    "TorchOptimizerCodecRegistry",
    "optimizer_codec_config",
    "optimizer_parameter_groups",
    "qualified_optimizer_type",
    "required_optimizer_codec_ids",
    "validate_optimizer_spec_codec",
]

_warn_flat_shim_import("wetrain.torch_optimizer_codec", "wetrain.torch.torch_optimizer_codec")
del _warn_flat_shim_import
