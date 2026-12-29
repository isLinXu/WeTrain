"""Compatibility re-export shim for wetrain.memory.artifacts."""

from __future__ import annotations

from .memory.artifacts import (
    ARTIFACT_PATTERNS,
    MANIFEST_KEY_NAMES,
    ArtifactRegistry,
    ArtifactRun,
    is_manifest_storage_key,
    manifest_storage_key,
)
from .ops._deprecation import warn_flat_shim_import as _warn_flat_shim_import

__all__ = [
    "ARTIFACT_PATTERNS",
    "ArtifactRegistry",
    "ArtifactRun",
    "MANIFEST_KEY_NAMES",
    "is_manifest_storage_key",
    "manifest_storage_key",
]

_warn_flat_shim_import("wetrain.artifacts", "wetrain.memory.artifacts")
del _warn_flat_shim_import
