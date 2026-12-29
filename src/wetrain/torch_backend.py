"""Compatibility re-export shim for wetrain.torch.torch_backend."""

from __future__ import annotations

from .ops._deprecation import warn_flat_shim_import as _warn_flat_shim_import
from .torch.torch_backend import (
    DataStateProvider,
    GeneratorStateBundle,
    SampleWeightFn,
    TorchComponents,
    TorchDistributedTransport,
    TorchExperiment,
    TorchRuntimeAdapter,
    _activation_mean,
    _batch_size,
    _detect_device_from_model,
    _export_optimizer_kwargs,
    _gradient_norm,
    _move_batch_to_device,
    _parameter_norm,
    _serialize_torch_value,
)

__all__ = [
    "DataStateProvider",
    "GeneratorStateBundle",
    "SampleWeightFn",
    "TorchComponents",
    "TorchDistributedTransport",
    "TorchExperiment",
    "TorchRuntimeAdapter",
    "_activation_mean",
    "_batch_size",
    "_detect_device_from_model",
    "_export_optimizer_kwargs",
    "_gradient_norm",
    "_move_batch_to_device",
    "_parameter_norm",
    "_serialize_torch_value",
]

_warn_flat_shim_import("wetrain.torch_backend", "wetrain.torch.torch_backend")
del _warn_flat_shim_import
