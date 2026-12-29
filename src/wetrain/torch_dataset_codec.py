"""Compatibility re-export shim for wetrain.torch.torch_dataset_codec."""

from __future__ import annotations

from .ops._deprecation import warn_flat_shim_import as _warn_flat_shim_import
from .torch.torch_dataset_codec import (
    TorchDatasetCodec,
    TorchDatasetCodecRegistry,
    dataset_codec_config,
    dataset_length,
    qualified_dataset_type,
    required_dataset_codec_ids,
    validate_dataset_spec_codec,
)

__all__ = [
    "TorchDatasetCodec",
    "TorchDatasetCodecRegistry",
    "dataset_codec_config",
    "dataset_length",
    "qualified_dataset_type",
    "required_dataset_codec_ids",
    "validate_dataset_spec_codec",
]

_warn_flat_shim_import("wetrain.torch_dataset_codec", "wetrain.torch.torch_dataset_codec")
del _warn_flat_shim_import
