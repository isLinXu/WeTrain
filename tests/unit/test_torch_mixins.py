from __future__ import annotations

import pytest

pytest.importorskip("torch")

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from wetrain.ops.adapters import AdapterSpec
from wetrain.torch.torch_adapter import TorchComponents, TorchRuntimeAdapter
from wetrain.torch.torch_distributed import (
    TorchDistributedMixin,
    TorchDistributedTransport,
    _default_loopback_interface,
)
from wetrain.torch.torch_loss import TorchLossMixin
from wetrain.torch.torch_mutations import TorchMutationMixin
from wetrain.torch.torch_step import TorchStepMixin


def adapter(*, model: nn.Module | None = None, scheduler=None) -> TorchRuntimeAdapter:
    x = torch.tensor([[0.0], [1.0], [2.0], [3.0]])
    y = torch.tensor([[0.0], [1.0], [2.0], [3.0]])
    if model is None:
        model = nn.Sequential(
            nn.Linear(1, 4),
            nn.ReLU(),
            nn.Linear(4, 1),
        )
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    dataloader = DataLoader(TensorDataset(x, y), batch_size=2)
    return TorchRuntimeAdapter(
        TorchComponents(
            model=model,
            optimizer=optimizer,
            dataloader=dataloader,
            loss_fn=nn.MSELoss(reduction="none"),
            scheduler=scheduler,
        )
    )


def test_adapter_inherits_mixins() -> None:
    assert issubclass(TorchRuntimeAdapter, TorchLossMixin)
    assert issubclass(TorchRuntimeAdapter, TorchStepMixin)
    assert issubclass(TorchRuntimeAdapter, TorchMutationMixin)
    assert issubclass(TorchRuntimeAdapter, TorchDistributedMixin)


def test_freeze_unfreeze_named_modules() -> None:
    runtime = adapter()
    frozen = runtime.freeze_modules(["0"])
    assert frozen
    assert any(name.startswith("0.") for name in runtime.frozen_parameter_names())

    thawed = runtime.unfreeze_modules(["0"])
    assert thawed
    assert not any(name.startswith("0.") for name in runtime.frozen_parameter_names())


def test_switch_optimizer_sgd_to_adam() -> None:
    runtime = adapter()
    assert runtime.components.optimizer.__class__.__name__ == "SGD"
    assert runtime.switch_optimizer("adam") == "adam"
    assert runtime.components.optimizer.__class__.__name__ == "Adam"


def test_inject_and_remove_lora() -> None:
    runtime = adapter()
    changed = runtime.inject_lora(AdapterSpec(module_names=["0", "2"], rank=2, alpha=1.0))
    assert changed == ["0", "2"]
    assert runtime.adapter_parameter_count() > 0
    assert set(runtime.active_adapters()) == {"0", "2"}

    removed = runtime.remove_lora(["0", "2"])
    assert removed == ["0", "2"]
    assert runtime.adapter_parameter_count() == 0
    assert runtime.active_adapters() == {}


def test_set_scheduler_gamma() -> None:
    model = nn.Linear(1, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.5)
    x = torch.tensor([[0.0], [1.0]])
    y = torch.tensor([[0.0], [1.0]])
    runtime = TorchRuntimeAdapter(
        TorchComponents(
            model=model,
            optimizer=optimizer,
            dataloader=DataLoader(TensorDataset(x, y), batch_size=2),
            loss_fn=nn.MSELoss(reduction="none"),
            scheduler=scheduler,
        )
    )
    assert runtime.set_scheduler_gamma(0.25) == 0.25
    assert runtime.components.scheduler.gamma == pytest.approx(0.25)


@pytest.mark.parametrize(
    "mutation_name, value",
    [
        ("set_scheduler_gamma", -0.1),
        ("set_difficulty_scale", -0.1),
        ("set_hard_sample_weight", -0.1),
        ("set_difficulty_scale", float("nan")),
        ("set_hard_sample_weight", float("inf")),
    ],
)
def test_native_scalar_mutations_reject_invalid_values_without_changing_controls(mutation_name, value) -> None:
    runtime = adapter()
    if mutation_name == "set_scheduler_gamma":
        scheduler = torch.optim.lr_scheduler.StepLR(runtime.components.optimizer, step_size=1, gamma=0.5)
        runtime.components.scheduler = scheduler
        runtime._scheduler_class = type(scheduler)
        runtime._scheduler_defaults = {"step_size": 1, "gamma": 0.5}

    with pytest.raises(ValueError):
        getattr(runtime, mutation_name)(value)

    assert runtime._difficulty_scale == 1.0
    assert runtime._hard_sample_weight == 1.0
    if runtime.components.scheduler is not None:
        assert runtime.components.scheduler.gamma == pytest.approx(0.5)


def test_managed_runtime_rejects_negative_initial_step_lr_gamma() -> None:
    model = nn.Linear(1, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=-0.1)
    with pytest.raises(ValueError, match="adjust_scheduler_gamma must be non-negative"):
        TorchRuntimeAdapter(
            TorchComponents(
                model=model,
                optimizer=optimizer,
                dataloader=DataLoader(TensorDataset(torch.ones(2, 1), torch.zeros(2, 1))),
                loss_fn=nn.MSELoss(),
                scheduler=scheduler,
            )
        )


def test_step_returns_metrics_and_reduces_loss() -> None:
    torch.manual_seed(0)
    model = nn.Linear(1, 1)
    x = torch.linspace(-1.0, 1.0, steps=32).unsqueeze(1)
    y = 2.0 * x + 0.5
    optimizer = torch.optim.SGD(model.parameters(), lr=0.2)
    runtime = TorchRuntimeAdapter(
        TorchComponents(
            model=model,
            optimizer=optimizer,
            dataloader=DataLoader(TensorDataset(x, y), batch_size=8, shuffle=True),
            loss_fn=nn.MSELoss(),
        )
    )
    losses: list[float] = []
    for _ in range(20):
        result = runtime.step(None)
        assert "loss" in result["metrics"]
        losses.append(float(result["metrics"]["loss"]))
    assert losses[-1] < losses[0]


def test_torch_step_reports_sample_work_units_and_throughput() -> None:
    runtime = adapter()
    result = runtime.step(None)

    assert result["data"]["work_unit_name"] == "samples"
    assert result["data"]["work_units"] == result["runtime"]["batch_size"]
    assert result["metrics"]["throughput_samples_per_sec"] == pytest.approx(
        result["data"]["work_units"] / (result["metrics"]["step_latency_ms"] / 1000.0)
    )


def test_work_unit_count_uses_global_batch_when_distributed(monkeypatch) -> None:
    runtime = adapter()
    runtime.execution.world_size = 4
    monkeypatch.setattr(runtime, "_distributed_active", lambda: True)

    assert runtime._work_units_for_step(3) == 12.0


def test_split_batch_dict_tuple_and_invalid() -> None:
    runtime = adapter()
    inputs = torch.tensor([[1.0], [2.0]])
    targets = torch.tensor([[3.0], [4.0]])

    split_tuple = runtime._split_batch((inputs, targets))
    assert torch.equal(split_tuple[0], inputs)
    assert torch.equal(split_tuple[1], targets)

    split_dict = runtime._split_batch({"inputs": inputs, "targets": targets})
    assert torch.equal(split_dict[0], inputs)
    assert torch.equal(split_dict[1], targets)

    with pytest.raises(ValueError, match="Expected batch"):
        runtime._split_batch({"x": inputs, "y": targets})


def test_reduce_to_batch_and_sample_weight_edges() -> None:
    runtime = adapter()
    scalar = torch.tensor(2.5)
    reduced = runtime._reduce_to_batch(scalar, 3)
    assert reduced.shape == (3,)
    assert torch.allclose(reduced, torch.tensor([2.5, 2.5, 2.5]))

    flat = torch.tensor([1.0, 2.0, 3.0, 4.0])
    assert torch.allclose(runtime._reduce_to_batch(flat, 4), flat)

    matrix = torch.tensor([[1.0, 3.0], [2.0, 4.0]])
    assert torch.allclose(runtime._reduce_to_batch(matrix, 2), torch.tensor([2.0, 3.0]))

    with pytest.raises(ValueError, match="batch dimension"):
        runtime._reduce_to_batch(torch.tensor([1.0, 2.0]), 3)

    runtime.set_hard_sample_weight(1.0)
    weights = runtime._sample_weights(torch.zeros(2, 1), per_sample_loss=torch.tensor([1.0, 9.0]))
    assert torch.allclose(weights, torch.ones(2))


def test_distributed_transport_inactive_without_dist_init() -> None:
    runtime = adapter()
    transport = TorchDistributedTransport(runtime)
    assert transport.is_active() is False
    decisions = transport.broadcast_decisions([])
    assert decisions == []


def test_default_loopback_interface_safe() -> None:
    name = _default_loopback_interface()
    assert name in {"lo", "lo0", None}


def test_eligible_checkpoint_modules_skips_batchnorm() -> None:
    model = nn.Sequential(
        nn.Linear(2, 2),
        nn.BatchNorm1d(2),
        nn.Linear(2, 1),
    )
    eligible = TorchRuntimeAdapter._eligible_checkpoint_modules(model)
    types = {type(module) for module in eligible}
    assert nn.BatchNorm1d not in types
    assert nn.Linear in types
