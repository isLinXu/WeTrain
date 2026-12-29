"""Compatibility re-export shim for wetrain.torch.launchers."""

from __future__ import annotations

from .ops._deprecation import warn_flat_shim_import as _warn_flat_shim_import
from .torch.launchers import (
    DeepSpeedLaunchConfig,
    LaunchCommand,
    TorchrunLaunchConfig,
    deepspeed_command,
    torchrun_command,
)

__all__ = [
    "DeepSpeedLaunchConfig",
    "LaunchCommand",
    "TorchrunLaunchConfig",
    "deepspeed_command",
    "torchrun_command",
]

_warn_flat_shim_import("wetrain.launchers", "wetrain.torch.launchers")
del _warn_flat_shim_import
