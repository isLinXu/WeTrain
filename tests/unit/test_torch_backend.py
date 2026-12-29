from __future__ import annotations

import pytest

pytest.importorskip("torch")

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from wetrain.torch.loss_strategy import CallableLossStrategy, DefaultLossStrategy
from wetrain.torch.torch_backend import TorchComponents, TorchRuntimeAdapter, _detect_device_from_model


def test_device_detection_uses_model_parameter_device_and_cpu_fallback() -> None:
    model = nn.Linear(1, 1)
    assert _detect_device_from_model(model) == "cpu"
    assert _detect_device_from_model(nn.Sequential()) == "cpu"

    meta_model = nn.Linear(1, 1, device="meta")
    assert _detect_device_from_model(meta_model) == "meta"


def adapter(
    loss_fn: nn.Module,
    *,
    sample_weight_fn=None,
    loss_strategy=None,
) -> TorchRuntimeAdapter:
    x = torch.tensor([[0.0], [1.0]])
    y = torch.tensor([[0.0], [1.0]])
    model = nn.Linear(1, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    dataloader = DataLoader(TensorDataset(x, y), batch_size=2)
    return TorchRuntimeAdapter(
        TorchComponents(
            model=model,
            optimizer=optimizer,
            dataloader=dataloader,
            loss_fn=loss_fn,
            sample_weight_fn=sample_weight_fn,
            loss_strategy=loss_strategy,
        )
    )


def test_per_sample_loss_uses_configured_reduction_aware_loss_fn() -> None:
    loss_fn = nn.L1Loss()
    runtime = adapter(loss_fn)
    predictions = torch.tensor([[2.0], [5.0]])
    targets = torch.tensor([[0.0], [1.0]])

    per_sample_loss = runtime._per_sample_loss(predictions, targets)

    assert torch.allclose(per_sample_loss, torch.tensor([2.0, 4.0]))
    assert loss_fn.reduction == "mean"


def test_per_sample_loss_calls_custom_loss_fn_instead_of_mse_fallback() -> None:
    class BatchL1Loss(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.calls = 0

        def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
            self.calls += 1
            return torch.abs(predictions - targets).view(predictions.shape[0], -1).mean(dim=1)

    loss_fn = BatchL1Loss()
    runtime = adapter(loss_fn)
    predictions = torch.tensor([[2.0], [5.0]])
    targets = torch.tensor([[0.0], [1.0]])

    per_sample_loss = runtime._per_sample_loss(predictions, targets)

    assert loss_fn.calls == 1
    assert torch.allclose(per_sample_loss, torch.tensor([2.0, 4.0]))


def test_default_loss_strategy_is_used_when_none_supplied() -> None:
    runtime = adapter(nn.L1Loss())
    assert isinstance(runtime._loss_strategy, DefaultLossStrategy)


def test_custom_loss_strategy_object_overrides_default() -> None:
    class DoubleLossStrategy:
        def __init__(self) -> None:
            self.calls = 0

        def per_sample_loss(self, loss_fn, predictions, targets):
            self.calls += 1
            return torch.abs(predictions - targets).view(predictions.shape[0], -1).mean(dim=1) * 2.0

    strategy = DoubleLossStrategy()
    runtime = adapter(nn.MSELoss(), loss_strategy=strategy)
    predictions = torch.tensor([[2.0], [5.0]])
    targets = torch.tensor([[0.0], [1.0]])

    per_sample_loss = runtime._per_sample_loss(predictions, targets)

    assert strategy.calls == 1
    assert torch.allclose(per_sample_loss, torch.tensor([4.0, 8.0]))


def test_callable_loss_strategy_is_wrapped() -> None:
    def my_strategy(loss_fn, predictions, targets):
        return torch.abs(predictions - targets).view(predictions.shape[0], -1).mean(dim=1)

    runtime = adapter(nn.MSELoss(), loss_strategy=CallableLossStrategy(my_strategy))
    predictions = torch.tensor([[2.0], [5.0]])
    targets = torch.tensor([[0.0], [1.0]])

    per_sample_loss = runtime._per_sample_loss(predictions, targets)

    assert torch.allclose(per_sample_loss, torch.tensor([2.0, 4.0]))


def test_sample_weights_use_per_sample_loss_as_hardness_signal() -> None:
    runtime = adapter(nn.MSELoss())
    runtime.set_hard_sample_weight(3.0)
    targets = torch.zeros(3, 1)
    per_sample_loss = torch.tensor([0.0, 5.0, 7.0])

    weights = runtime._sample_weights(targets, per_sample_loss=per_sample_loss)

    assert torch.allclose(weights, torch.tensor([1.0, 3.0, 3.0]))


def test_sample_weights_can_be_overridden_by_custom_strategy() -> None:
    def sample_weight_fn(
        predictions: torch.Tensor,
        targets: torch.Tensor,
        per_sample_loss: torch.Tensor,
    ) -> torch.Tensor:
        assert torch.allclose(predictions, torch.tensor([[1.0], [2.0]]))
        assert torch.allclose(targets, torch.tensor([[0.0], [0.0]]))
        assert torch.allclose(per_sample_loss, torch.tensor([1.0, 4.0]))
        return torch.tensor([0.5, 2.0])

    runtime = adapter(nn.MSELoss(), sample_weight_fn=sample_weight_fn)

    weights = runtime._sample_weights(
        torch.tensor([[0.0], [0.0]]),
        per_sample_loss=torch.tensor([1.0, 4.0]),
        predictions=torch.tensor([[1.0], [2.0]]),
    )

    assert torch.allclose(weights, torch.tensor([0.5, 2.0]))
