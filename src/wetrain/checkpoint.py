"""Compatibility re-export shim for wetrain.memory.checkpoint."""

from __future__ import annotations

from .memory.checkpoint import (
    CheckpointManager,
    ResumeConfig,
    StorageAwareExperimentMemory,
    build_checkpoint_manager,
    build_memory_storage,
    default_memory_storage_prefix,
)
from .ops._deprecation import warn_flat_shim_import as _warn_flat_shim_import

__all__ = [
    "CheckpointManager",
    "ResumeConfig",
    "StorageAwareExperimentMemory",
    "build_checkpoint_manager",
    "build_memory_storage",
    "default_memory_storage_prefix",
]

_warn_flat_shim_import("wetrain.checkpoint", "wetrain.memory.checkpoint")
del _warn_flat_shim_import
