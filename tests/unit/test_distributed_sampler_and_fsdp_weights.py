"""DistributedSampler wrapping and FSDP/ZeRO weight export helpers."""

from __future__ import annotations

import pytest

pytest.importorskip("torch")

from typing import Any

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler
from torch.utils.data.distributed import DistributedSampler

from wetrain.core.execution import DeepSpeedZeROConfig, ExecutionConfig
from wetrain.torch.torch_adapter import TorchComponents, TorchRuntimeAdapter
from wetrain.torch.torch_utils import maybe_wrap_distributed_dataloader

pytestmark = pytest.mark.torch


def test_maybe_wrap_distributed_dataloader_attaches_sampler() -> None:
    dataset = TensorDataset(torch.arange(8.0).unsqueeze(1), torch.arange(8.0).unsqueeze(1))
    loader = DataLoader(dataset, batch_size=2, shuffle=True)
    execution = ExecutionConfig(mode="ddp", world_size=2, rank=1)
    wrapped = maybe_wrap_distributed_dataloader(loader, execution, enabled=True)
    assert isinstance(wrapped.sampler, DistributedSampler)
    assert wrapped.sampler.rank == 1
    assert wrapped.sampler.num_replicas == 2
    assert wrapped.batch_sampler.sampler is wrapped.sampler


def test_maybe_wrap_preserves_custom_sampler() -> None:
    dataset = TensorDataset(torch.arange(4.0).unsqueeze(1), torch.arange(4.0).unsqueeze(1))
    weights = torch.ones(4)
    custom = WeightedRandomSampler(weights, num_samples=4, replacement=True)
    loader = DataLoader(dataset, batch_size=2, sampler=custom)
    execution = ExecutionConfig(mode="ddp", world_size=2, rank=0)
    wrapped = maybe_wrap_distributed_dataloader(loader, execution, enabled=True)
    assert wrapped is loader
    assert wrapped.sampler is custom


def test_maybe_wrap_for_fsdp_and_deepspeed_modes() -> None:
    dataset = TensorDataset(torch.arange(4.0).unsqueeze(1), torch.arange(4.0).unsqueeze(1))
    loader = DataLoader(dataset, batch_size=2)
    for mode in ("fsdp", "deepspeed_zero"):
        execution = ExecutionConfig(mode=mode, world_size=2, rank=0)
        wrapped = maybe_wrap_distributed_dataloader(loader, execution, enabled=True)
        assert isinstance(wrapped.sampler, DistributedSampler), mode


def test_optimizer_state_skipped_for_zero_stage2() -> None:
    class DeepSpeedEngine(nn.Module):
        def __init__(self, module: nn.Module) -> None:
            super().__init__()
            self.module = module

    model = nn.Linear(1, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    loader = DataLoader(TensorDataset(torch.zeros(2, 1), torch.zeros(2, 1)), batch_size=1)
    adapter = TorchRuntimeAdapter.__new__(TorchRuntimeAdapter)
    adapter.components = TorchComponents(
        model=DeepSpeedEngine(model),
        optimizer=optimizer,
        dataloader=loader,
        loss_fn=nn.MSELoss(),
        execution=ExecutionConfig(
            mode="deepspeed_zero",
            world_size=1,
            deepspeed_zero_config=DeepSpeedZeROConfig(stage=2),
        ),
    )
    adapter.execution = adapter.components.execution or ExecutionConfig()
    adapter._distributed_supported = False
    adapter._active_adapters = {}
    adapter._difficulty_scale = 1.0
    adapter._hard_sample_weight = 1.0
    adapter._iterator = iter(loader)
    adapter.device = torch.device("cpu")

    assert adapter._is_deepspeed_model() is True
    assert adapter._optimizer_state_dict_for_checkpoint() is None
    payload = adapter._weights_payload()
    assert payload["optimizer"] is None
    assert payload["optimizer_sharded"] is True


def test_fsdp_model_state_dict_uses_full_state_context(monkeypatch: pytest.MonkeyPatch) -> None:
    model = nn.Linear(1, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    loader = DataLoader(TensorDataset(torch.zeros(2, 1), torch.zeros(2, 1)), batch_size=1)
    adapter = TorchRuntimeAdapter.__new__(TorchRuntimeAdapter)
    adapter.components = TorchComponents(
        model=model,
        optimizer=optimizer,
        dataloader=loader,
        loss_fn=nn.MSELoss(),
        execution=ExecutionConfig(mode="fsdp", world_size=1, rank=0),
    )
    adapter.execution = adapter.components.execution or ExecutionConfig()
    adapter._distributed_supported = False
    adapter._active_adapters = {}
    adapter._difficulty_scale = 1.0
    adapter._hard_sample_weight = 1.0
    adapter._iterator = iter(loader)
    adapter.device = torch.device("cpu")

    called: dict[str, Any] = {"entered": False}

    class _FakeFSDP:
        @staticmethod
        def state_dict_type(module: Any, *_args: Any, **_kwargs: Any) -> Any:
            class _Ctx:
                def __enter__(self) -> Any:
                    called["entered"] = True
                    return module

                def __exit__(self, *_exc: Any) -> None:
                    return None

            return _Ctx()

    class _FakeCfg:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            called["cfg"] = kwargs

    class _StateDictType:
        FULL_STATE_DICT = "FULL"

    import torch.distributed.fsdp as fsdp_mod

    monkeypatch.setattr(fsdp_mod, "FullyShardedDataParallel", _FakeFSDP)
    monkeypatch.setattr(fsdp_mod, "FullStateDictConfig", _FakeCfg)
    monkeypatch.setattr(fsdp_mod, "StateDictType", _StateDictType)
    monkeypatch.setattr(adapter, "_is_fsdp_model", lambda: True)

    wrapped = nn.Linear(1, 1)
    adapter.components.model = wrapped
    state = adapter._model_state_dict_for_checkpoint()
    assert called["entered"] is True
    assert called["cfg"]["offload_to_cpu"] is True
    assert called["cfg"]["rank0_only"] is True
    assert "weight" in state
