"""DeepSpeed runtime backend for WeTrain — bridges PyTorch with DeepSpeed ZeRO."""

from __future__ import annotations

from typing import Any, cast

import torch
from torch import nn
from torch.optim import Optimizer

from ..core.execution import DeepSpeedZeROConfig


class DeepSpeedRuntimeAdapter:
    """Runtime adapter that wraps model/optimizer with DeepSpeed ZeRO.

    When DeepSpeed is installed, :meth:`initialize` builds a DeepSpeedEngine.
    When unavailable, all operations fall back to native PyTorch.
    """

    def __init__(
        self,
        model: nn.Module,
        optimizer: Optimizer,
        *,
        zero_config: DeepSpeedZeROConfig | None = None,
    ) -> None:
        self._zero_config = zero_config or DeepSpeedZeROConfig()
        self._deepspeed = self._try_import_deepspeed()
        self._engine: Any = None
        self._native_model = model
        self._native_optimizer = optimizer
        if self._deepspeed is not None:
            self._engine = self._wrap_with_deepspeed()

    @staticmethod
    def _try_import_deepspeed() -> Any | None:
        try:
            import deepspeed
            return deepspeed
        except ImportError:
            return None

    def _wrap_with_deepspeed(self) -> Any:
        import os

        ds = self._deepspeed
        if ds is None:
            return None
        ds_config = self._zero_config.to_deepspeed_config()
        if "LOCAL_RANK" not in os.environ:
            os.environ["LOCAL_RANK"] = "0"
        engine, *_ = ds.initialize(
            model=self._native_model,
            optimizer=self._native_optimizer,
            config=ds_config,
            dist_init_required=False,
        )
        return engine

    @property
    def is_deepspeed_enabled(self) -> bool:
        return self._engine is not None

    @property
    def model(self) -> Any:
        """Return the active model (DeepSpeedEngine or native nn.Module)."""
        if self._engine is not None:
            return self._engine
        return self._native_model

    @property
    def optimizer(self) -> Optimizer:
        """Return the active optimizer (DeepSpeed-wrapped or native)."""
        if self._engine is not None:
            return cast(Optimizer, self._engine.optimizer)
        return self._native_optimizer

    def backward(self, loss: torch.Tensor) -> None:
        """Backward pass using DeepSpeed or native PyTorch."""
        if self._engine is not None:
            self._engine.backward(loss)
        else:
            loss.backward()  # type: ignore[no-untyped-call, unused-ignore]

    def step(self) -> None:
        """Optimizer step using DeepSpeed or native PyTorch."""
        if self._engine is not None:
            self._engine.step()
        else:
            self._native_optimizer.step()
