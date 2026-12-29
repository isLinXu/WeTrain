"""Distributed decision transport via torch.distributed.

.. deprecated:: v0.3.0
    Re-exports from the canonical ``wetrain.torch`` implementation modules to eliminate
    code duplication. Kept for ``from wetrain.backends import X`` compatibility.
"""

from __future__ import annotations

from ..torch.torch_distributed import TorchDistributedTransport
from ..torch.torch_utils import _export_optimizer_kwargs, _serialize_torch_value

__all__ = [
    "TorchDistributedTransport",
    "_export_optimizer_kwargs",
    "_serialize_torch_value",
]
