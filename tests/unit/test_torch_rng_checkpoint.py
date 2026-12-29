from __future__ import annotations

import pytest

pytest.importorskip("torch")
pytest.importorskip("numpy")

import io
import random
from collections.abc import Callable
from typing import Any

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, Sampler, TensorDataset

from wetrain.core.execution import ExecutionConfig
from wetrain.torch.torch_adapter import TorchComponents, TorchRuntimeAdapter
from wetrain.torch.torch_backend import TorchExperiment


@pytest.fixture(autouse=True)
def preserve_non_torch_rng_state():
    python_state = random.getstate()
    try:
        import numpy as np
    except ImportError:
        np = None
    numpy_state = np.random.get_state() if np is not None else None
    yield
    random.setstate(python_state)
    if np is not None and numpy_state is not None:
        np.random.set_state(numpy_state)


def make_adapter(
    *,
    seed: int,
    capture_rng_state: bool,
    device: str = "cpu",
    model_factory: Callable[[], nn.Module] | None = None,
) -> TorchRuntimeAdapter:
    torch.manual_seed(seed)
    random.seed(seed)
    try:
        import numpy as np
    except ImportError:
        pass
    else:
        np.random.seed(seed)
    inputs = torch.ones(4, 2)
    targets = torch.zeros(4, 1)
    loader_generator = torch.Generator().manual_seed(7)
    model = (
        model_factory()
        if model_factory is not None
        else nn.Sequential(nn.Linear(2, 8), nn.Dropout(p=0.5), nn.Linear(8, 1))
    )
    optimizer = torch.optim.SGD(model.parameters(), lr=0.02, momentum=0.9)
    return TorchRuntimeAdapter(
        TorchComponents(
            model=model,
            optimizer=optimizer,
            dataloader=DataLoader(
                TensorDataset(inputs, targets), batch_size=1, generator=loader_generator
            ),
            loss_fn=nn.MSELoss(),
            device=device,
            capture_rng_state=capture_rng_state,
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


def test_checkpoint_restores_cpu_rng_for_dropout_next_step() -> None:
    source = make_adapter(seed=13, capture_rng_state=True)
    source.step(None)
    checkpoint = source.save_weights_bytes()
    expected = source.step(None)

    restored = make_adapter(seed=99, capture_rng_state=True)
    restored.load_weights_bytes(checkpoint)
    actual = restored.step(None)

    assert actual["metrics"]["loss"] == pytest.approx(expected["metrics"]["loss"], rel=0, abs=0)
    assert_tree_equal(restored.components.model.state_dict(), source.components.model.state_dict())
    assert_tree_equal(restored.components.optimizer.state_dict(), source.components.optimizer.state_dict())


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_checkpoint_restores_cuda_rng_for_dropout_next_step() -> None:
    source = make_adapter(seed=13, capture_rng_state=True, device="cuda")
    source.step(None)
    checkpoint = source.save_weights_bytes()
    expected = source.step(None)

    restored = make_adapter(seed=99, capture_rng_state=True, device="cuda")
    restored.load_weights_bytes(checkpoint)
    actual = restored.step(None)

    assert actual["metrics"]["loss"] == pytest.approx(expected["metrics"]["loss"], rel=0, abs=0)
    assert_tree_equal(restored.components.model.state_dict(), source.components.model.state_dict())
    assert_tree_equal(restored.components.optimizer.state_dict(), source.components.optimizer.state_dict())


def test_checkpoint_restores_python_rng_for_next_training_step() -> None:
    class PythonRandomModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.linear = nn.Linear(2, 1)

        def forward(self, inputs: torch.Tensor) -> torch.Tensor:
            return self.linear(inputs) + random.random()

    source = make_adapter(seed=13, capture_rng_state=True, model_factory=PythonRandomModel)
    source.step(None)
    checkpoint = source.save_weights_bytes()
    expected = source.step(None)

    restored = make_adapter(seed=99, capture_rng_state=True, model_factory=PythonRandomModel)
    restored.load_weights_bytes(checkpoint)
    actual = restored.step(None)

    assert actual["metrics"]["loss"] == pytest.approx(expected["metrics"]["loss"], rel=0, abs=0)
    assert_tree_equal(restored.components.model.state_dict(), source.components.model.state_dict())
    assert_tree_equal(restored.components.optimizer.state_dict(), source.components.optimizer.state_dict())


def test_checkpoint_restores_numpy_rng_for_next_training_step() -> None:
    numpy = pytest.importorskip("numpy")

    class NumpyRandomModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.linear = nn.Linear(2, 1)

        def forward(self, inputs: torch.Tensor) -> torch.Tensor:
            noise = torch.as_tensor(numpy.random.random(), device=inputs.device, dtype=inputs.dtype)
            return self.linear(inputs) + noise

    source = make_adapter(seed=13, capture_rng_state=True, model_factory=NumpyRandomModel)
    source.step(None)
    checkpoint = source.save_weights_bytes()
    expected = source.step(None)

    restored = make_adapter(seed=99, capture_rng_state=True, model_factory=NumpyRandomModel)
    restored.load_weights_bytes(checkpoint)
    actual = restored.step(None)

    assert actual["metrics"]["loss"] == pytest.approx(expected["metrics"]["loss"], rel=0, abs=0)
    assert_tree_equal(restored.components.model.state_dict(), source.components.model.state_dict())
    assert_tree_equal(restored.components.optimizer.state_dict(), source.components.optimizer.state_dict())


def test_data_cursor_and_global_rng_resume_with_stochastic_dataset() -> None:
    numpy = pytest.importorskip("numpy")

    class StochasticDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
        def __len__(self) -> int:
            return 6

        def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
            features = torch.tensor(
                [float(index), random.random(), float(numpy.random.random()), float(torch.rand(()))],
                dtype=torch.float32,
            )
            return features, features.sum().reshape(1)

    class CursorSampler(Sampler[int]):
        def __init__(self) -> None:
            self.cursor = 0

        def __iter__(self):
            while self.cursor < 6:
                index = self.cursor
                self.cursor += 1
                yield index

        def __len__(self) -> int:
            return 6

        def state_dict(self) -> dict[str, int]:
            return {"cursor": self.cursor}

        def validate_state_dict(self, state: dict[str, Any]) -> None:
            cursor = state.get("cursor")
            if type(cursor) is not int or not 0 <= cursor <= 6:
                raise ValueError("sampler cursor is invalid")

        def load_state_dict(self, state: dict[str, Any]) -> None:
            self.validate_state_dict(state)
            self.cursor = state["cursor"]

    def build(seed: int) -> tuple[TorchRuntimeAdapter, CursorSampler]:
        torch.manual_seed(seed)
        random.seed(seed)
        numpy.random.seed(seed)
        dataset = StochasticDataset()
        sampler = CursorSampler()
        model = nn.Linear(4, 1)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.03, momentum=0.9)
        adapter = TorchRuntimeAdapter(
            TorchComponents(
                model=model,
                optimizer=optimizer,
                dataloader=DataLoader(dataset, sampler=sampler, batch_size=2, num_workers=0),
                loss_fn=nn.MSELoss(),
                data_state_provider=sampler,
                capture_rng_state=True,
            )
        )
        return adapter, sampler

    source, _ = build(seed=13)
    source.step(None)
    checkpoint = source.save_weights_bytes()
    expected = source.step(None)

    restored, restored_sampler = build(seed=99)
    restored.load_weights_bytes(checkpoint)
    actual = restored.step(None)

    assert actual["metrics"]["loss"] == pytest.approx(expected["metrics"]["loss"], rel=0, abs=0)
    assert restored_sampler.cursor == 4
    assert_tree_equal(restored.components.model.state_dict(), source.components.model.state_dict())
    assert_tree_equal(restored.components.optimizer.state_dict(), source.components.optimizer.state_dict())


def test_rng_state_checkpoint_requires_matching_configuration() -> None:
    source_with_rng = make_adapter(seed=1, capture_rng_state=True)
    saved_with_rng = source_with_rng.save_weights_bytes()
    without_rng = make_adapter(seed=2, capture_rng_state=False)
    before = {name: tensor.clone() for name, tensor in without_rng.components.model.state_dict().items()}
    with pytest.raises(ValueError, match="configure capture_rng_state=True"):
        without_rng.load_weights_bytes(saved_with_rng)
    assert_tree_equal(without_rng.components.model.state_dict(), before)

    source_without_rng = make_adapter(seed=3, capture_rng_state=False)
    with_rng = make_adapter(seed=4, capture_rng_state=True)
    with pytest.raises(ValueError, match="missing PyTorch RNG state"):
        with_rng.load_weights_bytes(source_without_rng.save_weights_bytes())


def test_invalid_rng_state_is_rejected_before_model_restore() -> None:
    source = make_adapter(seed=5, capture_rng_state=True)
    payload = torch.load(io.BytesIO(source.save_weights_bytes()), weights_only=True)
    payload["torch_rng_state"]["cpu_state"] = torch.ones(4, dtype=torch.float32)
    buffer = io.BytesIO()
    torch.save(payload, buffer)

    target = make_adapter(seed=6, capture_rng_state=True)
    before = {name: tensor.clone() for name, tensor in target.components.model.state_dict().items()}
    with pytest.raises(ValueError, match="non-empty uint8 tensor"):
        target.load_weights_bytes(buffer.getvalue())
    assert_tree_equal(target.components.model.state_dict(), before)


def test_invalid_python_rng_state_is_rejected_before_model_restore() -> None:
    payload = torch.load(io.BytesIO(make_adapter(seed=5, capture_rng_state=True).save_weights_bytes()), weights_only=True)
    payload["torch_rng_state"]["python_state"] = (3, (1, 2), None)
    buffer = io.BytesIO()
    torch.save(payload, buffer)

    target = make_adapter(seed=6, capture_rng_state=True)
    before = {name: tensor.clone() for name, tensor in target.components.model.state_dict().items()}
    with pytest.raises(ValueError, match="Python RNG state"):
        target.load_weights_bytes(buffer.getvalue())
    assert_tree_equal(target.components.model.state_dict(), before)


def test_invalid_numpy_rng_state_is_rejected_before_model_restore() -> None:
    pytest.importorskip("numpy")
    payload = torch.load(io.BytesIO(make_adapter(seed=5, capture_rng_state=True).save_weights_bytes()), weights_only=True)
    payload["torch_rng_state"]["numpy_state"]["keys"][0] = 0x1_0000_0000
    buffer = io.BytesIO()
    torch.save(payload, buffer)

    target = make_adapter(seed=6, capture_rng_state=True)
    before = {name: tensor.clone() for name, tensor in target.components.model.state_dict().items()}
    with pytest.raises(ValueError, match="NumPy RNG state contains invalid keys"):
        target.load_weights_bytes(buffer.getvalue())
    assert_tree_equal(target.components.model.state_dict(), before)


def test_missing_numpy_rng_state_is_rejected_before_model_restore() -> None:
    pytest.importorskip("numpy")
    payload = torch.load(io.BytesIO(make_adapter(seed=5, capture_rng_state=True).save_weights_bytes()), weights_only=True)
    payload["torch_rng_state"].pop("numpy_state")
    buffer = io.BytesIO()
    torch.save(payload, buffer)

    target = make_adapter(seed=6, capture_rng_state=True)
    before = {name: tensor.clone() for name, tensor in target.components.model.state_dict().items()}
    with pytest.raises(ValueError, match="NumPy RNG state presence flag"):
        target.load_weights_bytes(buffer.getvalue())
    assert_tree_equal(target.components.model.state_dict(), before)


def test_numpy_rng_checkpoint_requires_numpy_before_model_restore(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("numpy")
    source = make_adapter(seed=5, capture_rng_state=True)
    checkpoint = source.save_weights_bytes()
    target = make_adapter(seed=6, capture_rng_state=True)
    before = {name: tensor.clone() for name, tensor in target.components.model.state_dict().items()}
    monkeypatch.setattr(TorchRuntimeAdapter, "_numpy_random_module", staticmethod(lambda: None))

    with pytest.raises(ValueError, match="requires NumPy"):
        target.load_weights_bytes(checkpoint)
    assert_tree_equal(target.components.model.state_dict(), before)


def test_legacy_torch_only_rng_checkpoint_remains_loadable() -> None:
    source = make_adapter(seed=5, capture_rng_state=True)
    payload = torch.load(io.BytesIO(source.save_weights_bytes()), weights_only=True)
    payload["torch_rng_state"].pop("python_state")
    payload["torch_rng_state"].pop("numpy_state")
    payload["torch_rng_state"]["schema_version"] = 1
    buffer = io.BytesIO()
    torch.save(payload, buffer)

    target = make_adapter(seed=6, capture_rng_state=True)
    target.load_weights_bytes(buffer.getvalue())
    assert_tree_equal(target.components.model.state_dict(), source.components.model.state_dict())


def test_rng_state_capture_rejects_multi_process_runtime() -> None:
    torch.manual_seed(7)
    model = nn.Linear(1, 1)
    with pytest.raises(ValueError, match="requires one process"):
        TorchRuntimeAdapter(
            TorchComponents(
                model=model,
                optimizer=torch.optim.SGD(model.parameters(), lr=0.1),
                dataloader=DataLoader(TensorDataset(torch.ones(2, 1), torch.zeros(2, 1))),
                loss_fn=nn.MSELoss(),
                execution=ExecutionConfig(mode="ddp", world_size=2),
                capture_rng_state=True,
            )
        )


def test_torch_experiment_builder_exposes_rng_checkpoint_option() -> None:
    model = nn.Linear(1, 1)
    experiment = TorchExperiment("rng-checkpoint-api").torch(
        model=model,
        optimizer=torch.optim.SGD(model.parameters(), lr=0.1),
        dataloader=DataLoader(TensorDataset(torch.ones(2, 1), torch.zeros(2, 1))),
        loss_fn=nn.MSELoss(),
        capture_rng_state=True,
    )
    assert experiment.torch_adapter.components.capture_rng_state is True
