"""Compatibility re-export shim for wetrain.ops.specs."""

from __future__ import annotations

from .ops._deprecation import warn_flat_shim_import as _warn_flat_shim_import
from .ops.specs import (
    ArtifactConfig,
    TorchAgentSpec,
    TorchDatasetSpec,
    TorchExecutionSpec,
    TorchLossSpec,
    TorchModelSpec,
    TorchOptimizerSpec,
    TorchSchedulerSpec,
    _validate_json_value,
)

__all__ = [
    "ArtifactConfig",
    "TorchAgentSpec",
    "TorchDatasetSpec",
    "TorchExecutionSpec",
    "TorchLossSpec",
    "TorchModelSpec",
    "TorchOptimizerSpec",
    "TorchSchedulerSpec",
    "_validate_json_value",
]

_warn_flat_shim_import("wetrain.specs", "wetrain.ops.specs")
del _warn_flat_shim_import
