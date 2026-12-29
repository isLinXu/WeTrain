from __future__ import annotations

import importlib
from typing import Any

from .types import TorchAutoTrainConfig, TorchAutoTrainResult

__all__ = [
    "TorchAutoTrainConfig",
    "TorchAutoTrainResult",
    "resolve_torch_device",
    "run_torch_autotrain",
]


def __getattr__(name: str) -> Any:
    if name in {"resolve_torch_device", "run_torch_autotrain"}:
        mod = importlib.import_module(".torch", __package__)
        return getattr(mod, name)
    raise AttributeError(f"module {__name__} has no attribute {name}")

