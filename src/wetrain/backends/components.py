"""PyTorch training component dataclasses and helper functions.

.. deprecated:: v0.3.0
    This module now re-exports from the canonical ``wetrain.torch`` implementation modules
    to eliminate code duplication. The previous standalone copy diverged from
    the source of truth (missing features, subtle bugs). All symbols are
    re-exported so ``from wetrain.backends import TorchComponents`` keeps working.
"""

from __future__ import annotations

from ..torch.data_state import DataStateProvider, GeneratorStateBundle
from ..torch.torch_adapter import TorchComponents
from ..torch.torch_utils import (
    SampleWeightFn,
    _activation_mean,
    _batch_size,
    _gradient_norm,
    _move_batch_to_device,
    _parameter_norm,
)

__all__ = [
    "SampleWeightFn",
    "DataStateProvider",
    "GeneratorStateBundle",
    "TorchComponents",
    "_move_batch_to_device",
    "_batch_size",
    "_gradient_norm",
    "_parameter_norm",
    "_activation_mean",
]
