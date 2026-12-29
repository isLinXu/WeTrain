"""Deprecation helpers for frozen compatibility import surfaces."""

from __future__ import annotations

import warnings


def warn_flat_shim_import(shim_module: str, canonical_module: str) -> None:
    """Warn that a flat compatibility module was imported directly."""
    warnings.warn(
        f"{shim_module} is a deprecated compatibility shim and will be removed in a future release; "
        f"use {canonical_module} instead.",
        FutureWarning,
        stacklevel=3,
    )


def warn_compatibility_package_import(package: str, migration_note: str) -> None:
    """Warn that a deprecated compatibility package was imported directly."""
    warnings.warn(
        f"{package} is a deprecated compatibility package and will be removed in a future release; "
        f"{migration_note}",
        FutureWarning,
        stacklevel=3,
    )
