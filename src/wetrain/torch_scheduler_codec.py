"""Compatibility re-export shim for wetrain.torch.torch_scheduler_codec."""

from __future__ import annotations

from .ops._deprecation import warn_flat_shim_import as _warn_flat_shim_import
from .torch.torch_scheduler_codec import (
    TorchSchedulerCodec,
    TorchSchedulerCodecRegistry,
    qualified_scheduler_type,
    required_scheduler_codec_ids,
    scheduler_codec_config,
    validate_scheduler_spec_codec,
)

__all__ = [
    "TorchSchedulerCodec",
    "TorchSchedulerCodecRegistry",
    "qualified_scheduler_type",
    "required_scheduler_codec_ids",
    "scheduler_codec_config",
    "validate_scheduler_spec_codec",
]

_warn_flat_shim_import("wetrain.torch_scheduler_codec", "wetrain.torch.torch_scheduler_codec")
del _warn_flat_shim_import
