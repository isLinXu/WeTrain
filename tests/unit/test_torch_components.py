"""Tests for wetrain.torch.torch_components dataclass."""

from __future__ import annotations

import pytest

pytest.importorskip("torch")

import pytest
import torch
from torch import nn
from torch.optim import SGD, Optimizer
from torch.utils.data import DataLoader, TensorDataset

from wetrain.torch.loss_strategy import DefaultLossStrategy, LossStrategy
from wetrain.torch.torch_components import TorchComponents
from wetrain.torch.torch_utils import SampleWeightFn


class TestTorchComponents:
    """Cover TorchComponents dataclass construction and field defaults."""

    @pytest.fixture
    def minimal_components(self) -> TorchComponents:
        """Return a minimally valid TorchComponents instance."""
        model = nn.Linear(2, 1)
        dataset = TensorDataset(
            torch.randn(4, 2),
            torch.randn(4, 1),
        )
        dataloader = DataLoader(dataset, batch_size=2)
        optimizer = SGD(model.parameters(), lr=0.01)
        loss_fn = nn.MSELoss()
        return TorchComponents(
            model=model,
            optimizer=optimizer,
            dataloader=dataloader,
            loss_fn=loss_fn,
        )

    def test_minimal_construction(self, minimal_components: TorchComponents) -> None:
        """All required fields must be populated."""
        assert isinstance(minimal_components.model, nn.Module)
        assert isinstance(minimal_components.optimizer, Optimizer)
        assert isinstance(minimal_components.dataloader, DataLoader)
        assert isinstance(minimal_components.loss_fn, nn.Module)

    def test_default_fields(self, minimal_components: TorchComponents) -> None:
        """Optional fields must carry their documented defaults."""
        assert minimal_components.scheduler is None
        assert minimal_components.device == "cpu"
        assert minimal_components.use_amp is False
        assert minimal_components.use_compile is False
        assert minimal_components.compile_backend is None
        assert minimal_components.execution is None
        assert minimal_components.sample_weight_fn is None
        assert minimal_components.loss_strategy is None

    def test_custom_device(self, minimal_components: TorchComponents) -> None:
        """The ``device`` field can be overridden."""
        minimal_components.device = "cuda"
        assert minimal_components.device == "cuda"

    def test_custom_amp_flag(self, minimal_components: TorchComponents) -> None:
        """The ``use_amp`` flag can be toggled."""
        minimal_components.use_amp = True
        assert minimal_components.use_amp is True

    def test_custom_compile_flag(self, minimal_components: TorchComponents) -> None:
        """The ``use_compile`` flag can be toggled."""
        minimal_components.use_compile = True
        assert minimal_components.use_compile is True

    def test_custom_compile_backend(self, minimal_components: TorchComponents) -> None:
        """The ``compile_backend`` field can be set."""
        minimal_components.compile_backend = "inductor"
        assert minimal_components.compile_backend == "inductor"

    def test_custom_scheduler(self, minimal_components: TorchComponents) -> None:
        """The ``scheduler`` field accepts an arbitrary object."""
        scheduler = {"type": "step", "step_size": 10}
        minimal_components.scheduler = scheduler
        assert minimal_components.scheduler is scheduler

    def test_custom_execution(self, minimal_components: TorchComponents) -> None:
        """The ``execution`` field accepts an arbitrary object."""
        execution = {"epochs": 5}
        minimal_components.execution = execution
        assert minimal_components.execution is execution

    def test_custom_sample_weight_fn(self, minimal_components: TorchComponents) -> None:
        """The ``sample_weight_fn`` field accepts a callable."""

        def weight_fn(loss: torch.Tensor, pred: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
            return torch.ones_like(loss)

        minimal_components.sample_weight_fn = weight_fn
        assert minimal_components.sample_weight_fn is weight_fn

    def test_custom_loss_strategy(self, minimal_components: TorchComponents) -> None:
        """The ``loss_strategy`` field accepts a LossStrategy instance."""
        strategy = DefaultLossStrategy()
        minimal_components.loss_strategy = strategy
        assert minimal_components.loss_strategy is strategy
        assert isinstance(minimal_components.loss_strategy, LossStrategy)

    def test_dataclass_equality(self, minimal_components: TorchComponents) -> None:
        """Two identical dataclass instances must compare equal."""
        other = TorchComponents(
            model=minimal_components.model,
            optimizer=minimal_components.optimizer,
            dataloader=minimal_components.dataloader,
            loss_fn=minimal_components.loss_fn,
        )
        assert minimal_components == other

    def test_dataclass_inequality(self, minimal_components: TorchComponents) -> None:
        """Instances with differing fields must not compare equal."""
        other = TorchComponents(
            model=minimal_components.model,
            optimizer=minimal_components.optimizer,
            dataloader=minimal_components.dataloader,
            loss_fn=minimal_components.loss_fn,
            device="cuda",
        )
        assert minimal_components != other

    def test_repr_contains_class_name(self, minimal_components: TorchComponents) -> None:
        """The auto-generated repr must include the class name."""
        assert "TorchComponents" in repr(minimal_components)
