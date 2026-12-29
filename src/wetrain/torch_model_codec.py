"""Compatibility re-export shim for wetrain.torch.torch_model_codec."""

from __future__ import annotations

from .ops._deprecation import warn_flat_shim_import as _warn_flat_shim_import
from .torch.torch_model_codec import (
    TorchModelCodec,
    TorchModelCodecRegistry,
    model_codec_config,
    qualified_model_type,
    required_model_codec_ids,
    validate_model_spec_codecs,
)

__all__ = [
    "TorchModelCodec",
    "TorchModelCodecRegistry",
    "model_codec_config",
    "qualified_model_type",
    "required_model_codec_ids",
    "validate_model_spec_codecs",
]

_warn_flat_shim_import("wetrain.torch_model_codec", "wetrain.torch.torch_model_codec")
del _warn_flat_shim_import
