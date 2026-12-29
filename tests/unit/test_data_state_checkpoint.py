from __future__ import annotations

import pytest

pytest.importorskip("torch")

import io
import json
import random
import warnings
from typing import Any

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, Sampler, TensorDataset

import wetrain
from wetrain import DataStateProvider, GeneratorStateBundle
from wetrain.core.execution import ExecutionConfig
from wetrain.torch.torch_adapter import TorchComponents, TorchRuntimeAdapter
from wetrain.torch.torch_backend import TorchExperiment


class CursorSampler(Sampler[int]):
    """A deterministic, single-process sampler with explicit resume state."""

    def __init__(self, dataset: TensorDataset) -> None:
        self.indices = list(range(len(dataset)))
        self.epoch = 0
        self.cursor = 0

    def __iter__(self):
        if self.cursor == len(self.indices):
            self.cursor = 0
            self.epoch += 1
        while self.cursor < len(self.indices):
            index = self.indices[self.cursor]
            self.cursor += 1
            yield index

    def __len__(self) -> int:
        return len(self.indices)

    def state_dict(self) -> dict[str, Any]:
        return {"indices": self.indices, "epoch": self.epoch, "cursor": self.cursor}

    def validate_state_dict(self, state: dict[str, Any]) -> None:
        if state.get("indices") != self.indices:
            raise ValueError("sampler dataset order does not match")
        cursor = state.get("cursor")
        epoch = state.get("epoch")
        if type(cursor) is not int or not 0 <= cursor <= len(self.indices):
            raise ValueError("sampler cursor is invalid")
        if type(epoch) is not int or epoch < 0:
            raise ValueError("sampler epoch is invalid")

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.validate_state_dict(state)
        cursor = state["cursor"]
        self.epoch = state["epoch"]
        self.cursor = cursor


def build_adapter(
    *, seed: int, provider: bool = True, num_workers: int = 0, indices: list[int] | None = None
) -> TorchRuntimeAdapter:
    torch.manual_seed(seed)
    dataset = TensorDataset(
        torch.arange(4, dtype=torch.float32).reshape(-1, 1),
        torch.arange(4, dtype=torch.float32).reshape(-1, 1) * 2,
    )
    sampler = CursorSampler(dataset)
    if indices is not None:
        sampler.indices = list(indices)
    model = nn.Linear(1, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9)
    loader = DataLoader(dataset, sampler=sampler, batch_size=2, num_workers=num_workers)
    return TorchRuntimeAdapter(
        TorchComponents(
            model=model,
            optimizer=optimizer,
            dataloader=loader,
            loss_fn=nn.MSELoss(),
            data_state_provider=sampler if provider else None,
        )
    )


def assert_tree_equal(actual: Any, expected: Any) -> None:
    if isinstance(expected, torch.Tensor):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            assert_tree_equal(actual[key], expected[key])
    elif isinstance(expected, (list, tuple)):
        assert len(actual) == len(expected)
        for actual_item, expected_item in zip(actual, expected, strict=True):
            assert_tree_equal(actual_item, expected_item)
    else:
        assert actual == expected


def test_managed_checkpoint_restores_next_batch_from_provider() -> None:
    source = build_adapter(seed=1)
    source.step(None)
    checkpoint = source.save_weights_bytes()

    payload = torch.load(io.BytesIO(checkpoint), weights_only=True)
    assert json.loads(payload["data_state"]["state_json"]) == {
        "cursor": 2,
        "epoch": 0,
        "indices": [0, 1, 2, 3],
    }

    expected = source.step(None)
    expected_next_epoch = source.step(None)
    restored = build_adapter(seed=99)
    restored.load_weights_bytes(checkpoint)
    actual = restored.step(None)
    actual_next_epoch = restored.step(None)

    assert actual["metrics"]["loss"] == pytest.approx(expected["metrics"]["loss"], rel=0, abs=0)
    assert actual_next_epoch["metrics"]["loss"] == pytest.approx(
        expected_next_epoch["metrics"]["loss"], rel=0, abs=0
    )
    for name, tensor in source.components.model.state_dict().items():
        torch.testing.assert_close(restored.components.model.state_dict()[name], tensor, rtol=0, atol=0)
    assert_tree_equal(
        restored.components.optimizer.state_dict(),
        source.components.optimizer.state_dict(),
    )
    assert restored.components.dataloader.sampler.epoch == 1
    assert restored.components.dataloader.sampler.cursor == 2


@pytest.mark.parametrize("bit_generator_name", ["PCG64", "MT19937"])
def test_provider_restores_independent_dataset_generators_and_next_update(bit_generator_name: str) -> None:
    np = pytest.importorskip("numpy")

    class IndependentRngDataset(Dataset):
        def __init__(self, seed: int) -> None:
            self.python_rng = random.Random(seed)
            bit_generator = getattr(np.random, bit_generator_name)(seed + 1)
            self.numpy_rng = np.random.Generator(bit_generator)
            self.torch_rng = torch.Generator().manual_seed(seed + 2)

        def __len__(self) -> int:
            return 4

        def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
            inputs = torch.tensor(
                [
                    float(index),
                    self.python_rng.random(),
                    float(self.numpy_rng.random()),
                    float(torch.rand((), generator=self.torch_rng)),
                ],
                dtype=torch.float32,
            )
            return inputs, inputs.sum().reshape(1)

    class IndependentRngProvider:
        def __init__(self, dataset: IndependentRngDataset, sampler: CursorSampler) -> None:
            self.dataset = dataset
            self.sampler = sampler
            self.generators = GeneratorStateBundle(
                {
                    "dataset.python": dataset.python_rng,
                    "dataset.numpy": dataset.numpy_rng,
                    "dataset.torch": dataset.torch_rng,
                }
            )

        def state_dict(self) -> dict[str, Any]:
            return {
                "dataset": "independent-rng-dataset-v1",
                "sampler": self.sampler.state_dict(),
                "generators": self.generators.state_dict(),
            }

        def validate_state_dict(self, state: dict[str, Any]) -> None:
            if state.get("dataset") != "independent-rng-dataset-v1":
                raise ValueError("independent RNG dataset identity does not match")
            sampler_state = state.get("sampler")
            if not isinstance(sampler_state, dict):
                raise ValueError("independent RNG sampler state is missing")
            self.sampler.validate_state_dict(sampler_state)
            generators_state = state.get("generators")
            if not isinstance(generators_state, dict):
                raise ValueError("independent RNG generator state is missing")
            self.generators.validate_state_dict(generators_state)

        def load_state_dict(self, state: dict[str, Any]) -> None:
            self.validate_state_dict(state)
            self.sampler.load_state_dict(state["sampler"])
            self.generators.load_state_dict(state["generators"])

    def build(seed: int) -> TorchRuntimeAdapter:
        torch.manual_seed(seed)
        dataset = IndependentRngDataset(seed)
        sampler = CursorSampler(dataset)  # type: ignore[arg-type]
        model = nn.Linear(4, 1)
        provider = IndependentRngProvider(dataset, sampler)
        return TorchRuntimeAdapter(
            TorchComponents(
                model=model,
                optimizer=torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9),
                dataloader=DataLoader(dataset, sampler=sampler, batch_size=2),
                loss_fn=nn.MSELoss(),
                data_state_provider=provider,
            )
        )

    source = build(seed=41)
    source.step(None)
    checkpoint = source.save_weights_bytes()
    expected = source.step(None)

    restored = build(seed=97)
    restored.load_weights_bytes(checkpoint)
    actual = restored.step(None)

    assert actual["metrics"]["loss"] == pytest.approx(expected["metrics"]["loss"], rel=0, abs=0)
    for source_parameter, restored_parameter in zip(
        source.components.model.parameters(), restored.components.model.parameters(), strict=True
    ):
        torch.testing.assert_close(restored_parameter, source_parameter, rtol=0, atol=0)
    assert_tree_equal(restored.components.optimizer.state_dict(), source.components.optimizer.state_dict())


def test_generator_bundle_rejects_mismatched_or_invalid_state() -> None:
    generator = torch.Generator().manual_seed(13)
    bundle = GeneratorStateBundle({"dataset": generator})
    state = json.loads(json.dumps(bundle.state_dict()))
    bundle.validate_state_dict(state)

    state["generators"]["dataset"]["device"] = "cuda:0"
    with pytest.raises(ValueError, match="device.*does not match"):
        bundle.validate_state_dict(state)

    state = json.loads(json.dumps(bundle.state_dict()))
    state["generators"]["dataset"]["state"][0] = 256
    with pytest.raises(ValueError, match="integers in \\[0, 255\\]"):
        bundle.validate_state_dict(state)


def test_checkpoint_requires_matching_data_state_provider() -> None:
    source = build_adapter(seed=1)
    checkpoint_with_state = source.save_weights_bytes()
    target_without_provider = build_adapter(seed=2, provider=False)
    before = {name: tensor.clone() for name, tensor in target_without_provider.components.model.state_dict().items()}

    with pytest.raises(ValueError, match="configure a matching data_state_provider"):
        target_without_provider.load_weights_bytes(checkpoint_with_state)

    for name, tensor in before.items():
        torch.testing.assert_close(target_without_provider.components.model.state_dict()[name], tensor)

    source_without_state = build_adapter(seed=3, provider=False)
    target_with_provider = build_adapter(seed=4)
    with pytest.raises(ValueError, match="missing data state"):
        target_with_provider.load_weights_bytes(source_without_state.save_weights_bytes())
    assert target_with_provider.components.dataloader.sampler.cursor == 0

    target_wrong_dataset = build_adapter(seed=5, indices=[3, 2, 1, 0])
    before = {name: tensor.clone() for name, tensor in target_wrong_dataset.components.model.state_dict().items()}
    with pytest.raises(ValueError, match="dataset order does not match"):
        target_wrong_dataset.load_weights_bytes(checkpoint_with_state)
    for name, tensor in before.items():
        torch.testing.assert_close(target_wrong_dataset.components.model.state_dict()[name], tensor)
    assert target_wrong_dataset.components.dataloader.sampler.cursor == 0


def test_ddp_checkpoint_omits_data_state_when_no_rank_uses_a_provider(monkeypatch) -> None:
    adapter = build_adapter(seed=7, provider=False)
    monkeypatch.setattr(adapter, "_distributed_active", lambda: True)
    monkeypatch.setattr(
        adapter,
        "_gather_rank_records",
        lambda record: [dict(record), dict(record)],
    )

    assert adapter._export_data_state(None) is None


def test_ddp_checkpoint_rejects_provider_present_on_only_some_ranks(monkeypatch) -> None:
    adapter = build_adapter(seed=8, provider=False)
    monkeypatch.setattr(adapter, "_distributed_active", lambda: True)
    monkeypatch.setattr(
        adapter,
        "_gather_rank_records",
        lambda record: [dict(record), {"ok": True, "provider_present": True, "state_json": "{}"}],
    )

    with pytest.raises(ValueError, match="matching data_state_provider is required on every DDP rank"):
        adapter._export_data_state(None)


def test_provider_rejects_worker_prefetch_before_creating_iterator() -> None:
    dataset = TensorDataset(torch.ones(2, 1), torch.zeros(2, 1))
    sampler = CursorSampler(dataset)
    model = nn.Linear(1, 1)
    with pytest.raises(ValueError, match="num_workers=0"):
        TorchRuntimeAdapter(
            TorchComponents(
                model=model,
                optimizer=torch.optim.SGD(model.parameters(), lr=0.1),
                dataloader=DataLoader(dataset, sampler=sampler, batch_size=1, num_workers=1),
                loss_fn=nn.MSELoss(),
                data_state_provider=sampler,
            )
        )


def test_provider_rejects_sharded_distributed_execution() -> None:
    dataset = TensorDataset(torch.ones(2, 1), torch.zeros(2, 1))
    sampler = CursorSampler(dataset)
    model = nn.Linear(1, 1)
    with pytest.raises(ValueError, match="supports DDP only"):
        TorchRuntimeAdapter(
            TorchComponents(
                model=model,
                optimizer=torch.optim.SGD(model.parameters(), lr=0.1),
                dataloader=DataLoader(dataset, sampler=sampler, batch_size=1),
                loss_fn=nn.MSELoss(),
                execution=ExecutionConfig(mode="fsdp", world_size=2),
                data_state_provider=sampler,
            )
        )


def test_provider_state_must_be_json_native() -> None:
    adapter = build_adapter(seed=1)

    class _BadProvider:
        def state_dict(self) -> dict[str, Any]:
            return {"cursor": float("nan")}

        def validate_state_dict(self, state: dict[str, Any]) -> None:
            pass

        def load_state_dict(self, state: dict[str, Any]) -> None:
            pass

    adapter.components.data_state_provider = _BadProvider()  # type: ignore[assignment]
    with pytest.raises(ValueError, match="non-finite"):
        adapter.save_weights_bytes()


def test_provider_validates_its_snapshot_before_checkpoint_export() -> None:
    adapter = build_adapter(seed=1)

    class _InvalidSnapshot:
        def state_dict(self) -> dict[str, Any]:
            return {"cursor": 999}

        def validate_state_dict(self, state: dict[str, Any]) -> None:
            if state["cursor"] > 4:
                raise ValueError("cursor exceeds dataset length")

        def load_state_dict(self, state: dict[str, Any]) -> None:
            self.validate_state_dict(state)

    adapter.components.data_state_provider = _InvalidSnapshot()  # type: ignore[assignment]
    with pytest.raises(ValueError, match="cursor exceeds dataset length"):
        adapter.save_weights_bytes()


def test_torch_experiment_builder_accepts_data_state_provider() -> None:
    dataset = TensorDataset(torch.ones(2, 1), torch.zeros(2, 1))
    sampler = CursorSampler(dataset)
    model = nn.Linear(1, 1)
    experiment = TorchExperiment("data-state-provider-api").torch(
        model=model,
        optimizer=torch.optim.SGD(model.parameters(), lr=0.1),
        dataloader=DataLoader(dataset, sampler=sampler, batch_size=1),
        loss_fn=nn.MSELoss(),
        data_state_provider=sampler,
    )
    assert experiment.torch_adapter.components.data_state_provider is sampler


def test_data_state_checkpoint_helpers_are_public() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        from wetrain.backends import (
            DataStateProvider as BackendDataStateProvider,
        )
        from wetrain.backends import (
            GeneratorStateBundle as BackendGeneratorStateBundle,
        )
        from wetrain.torch_backend import (
            GeneratorStateBundle as TorchGeneratorStateBundle,
        )
        from wetrain.torch_backend import __all__ as torch_backend_exports

    assert DataStateProvider.__module__ == "wetrain.torch.data_state"
    assert DataStateProvider is BackendDataStateProvider
    assert "DataStateProvider" in wetrain.__all__
    assert "DataStateProvider" in torch_backend_exports
    assert wetrain.GeneratorStateBundle is BackendGeneratorStateBundle
    assert wetrain.GeneratorStateBundle is TorchGeneratorStateBundle
    assert "GeneratorStateBundle" in wetrain.__all__
    assert "GeneratorStateBundle" in torch_backend_exports
