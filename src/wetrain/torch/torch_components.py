"""PyTorch training component dataclasses."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from torch import nn
from torch.optim import Optimizer
from torch.utils.data import DataLoader

from .data_state import DataStateProvider
from .loss_strategy import LossStrategy
from .torch_utils import SampleWeightFn


@dataclass
class TorchComponents:
    """Concrete PyTorch training components for a WeTrain experiment."""

    model: nn.Module
    optimizer: Optimizer
    dataloader: DataLoader[Any]
    loss_fn: nn.Module
    scheduler: Any | None = None
    device: str = "cpu"
    use_amp: bool = False
    use_compile: bool = False
    compile_backend: str | None = None
    execution: Any | None = None
    sample_weight_fn: SampleWeightFn | None = None
    loss_strategy: LossStrategy | None = None
    min_lr: float = 0.0
    auxiliary_loss_weights: dict[str, float] | None = None
    auxiliary_loss_default_weight: float = 1.0
    data_state_provider: DataStateProvider | None = None
    capture_rng_state: bool = False
    max_grad_norm: float | None = None
    replay_worker_rng_state: bool = False
