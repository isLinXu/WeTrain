"""Compatibility re-export shim for wetrain.torch.distributed_mutation."""

from __future__ import annotations

from .ops._deprecation import warn_flat_shim_import as _warn_flat_shim_import
from .torch.distributed_mutation import (
    ConsistencyReport,
    DistributedMutationBroadcast,
    DistributedMutationConfig,
    _fnv1a_hash,
    _hash_dict,
    _hash_sequence,
)

__all__ = [
    "ConsistencyReport",
    "DistributedMutationBroadcast",
    "DistributedMutationConfig",
    "_fnv1a_hash",
    "_hash_dict",
    "_hash_sequence",
]

_warn_flat_shim_import("wetrain.distributed_mutation", "wetrain.torch.distributed_mutation")
del _warn_flat_shim_import
