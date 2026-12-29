"""Compatibility re-export shim for wetrain.torch.torch_agent_spec."""

from __future__ import annotations

from .ops._deprecation import warn_flat_shim_import as _warn_flat_shim_import
from .torch.torch_agent_spec import (
    TorchAgentCodec,
    TorchAgentCodecRegistry,
    build_agent_from_spec,
    export_agent_spec,
    required_agent_codec_ids,
)

__all__ = [
    "TorchAgentCodec",
    "TorchAgentCodecRegistry",
    "build_agent_from_spec",
    "export_agent_spec",
    "required_agent_codec_ids",
]

_warn_flat_shim_import("wetrain.torch_agent_spec", "wetrain.torch.torch_agent_spec")
del _warn_flat_shim_import
