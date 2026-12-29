from __future__ import annotations

import pytest

pytest.importorskip("torch")

import random

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from wetrain import TorchAutoTrainConfig, resolve_torch_device, run_torch_autotrain


def test_resolve_torch_device_accepts_explicit_cpu() -> None:
    assert resolve_torch_device("cpu") == "cpu"


def test_run_torch_autotrain_executes_small_cpu_sweep(tmp_path) -> None:
    torch.manual_seed(7)
    x = torch.linspace(-1.0, 1.0, steps=24).unsqueeze(1)
    y = 2.0 * x - 0.5

    def model_factory() -> nn.Module:
        torch.manual_seed(7)
        return nn.Sequential(nn.Linear(1, 4), nn.Tanh(), nn.Linear(4, 1))

    def dataloader_factory() -> DataLoader:
        return DataLoader(TensorDataset(x, y), batch_size=8, shuffle=False)

    result = run_torch_autotrain(
        model_factory=model_factory,
        dataloader_factory=dataloader_factory,
        loss_factory=nn.MSELoss,
        optimizer_factory=lambda params, lr: torch.optim.SGD(params, lr=lr),
        config=TorchAutoTrainConfig(
            name="unit-autotrain",
            max_steps=3,
            candidate_learning_rates=[0.05, 0.01],
            max_rounds=1,
            device="cpu",
            artifact_root=tmp_path,
            enable_checkpoints=False,
            enable_memory=False,
            adaptive_lr_patience=None,
            warmup_steps=0,
        ),
    )

    assert result.device == "cpu"
    assert result.report.passed is True
    assert len(result.report.runs) == 2
    assert result.best_run is not None
    assert result.best_runtime_result is not None
    assert result.report.report_path == tmp_path / "unit-autotrain" / "research" / "research-report.json"
    assert result.report.report_path.exists()


def test_run_torch_autotrain_reseeds_each_candidate_and_restores_global_rngs(tmp_path) -> None:
    numpy = pytest.importorskip("numpy")
    x = torch.arange(8, dtype=torch.float32).unsqueeze(1)
    y = 0.25 * x + 1.0

    def run(name: str, rates: list[float]):
        models: list[tuple[nn.Module, list[torch.Tensor], float, float]] = []

        def model_factory() -> nn.Module:
            model = nn.Linear(1, 1)
            batches: list[torch.Tensor] = []
            python_sample = random.random()
            numpy_sample = float(numpy.random.random())
            model.register_forward_pre_hook(
                lambda _module, args: batches.append(args[0].detach().clone())
            )
            models.append((model, batches, python_sample, numpy_sample))
            return model

        result = run_torch_autotrain(
            model_factory=model_factory,
            dataloader_factory=lambda: DataLoader(
                TensorDataset(x, y), batch_size=2, shuffle=True
            ),
            loss_factory=nn.MSELoss,
            optimizer_factory=lambda params, lr: torch.optim.SGD(params, lr=lr),
            config=TorchAutoTrainConfig(
                name=name,
                max_steps=2,
                candidate_learning_rates=rates,
                max_rounds=1,
                device="cpu",
                seed=12345,
                artifact_root=tmp_path,
                enable_checkpoints=False,
                enable_memory=False,
                adaptive_lr_patience=None,
            ),
        )
        assert len(models) == len(result.report.runs) == len(rates)
        return {
            float(run.variant["learning_rate"]): {
                "metric": run.metric,
                "initial_weight": float(models[index][0].weight.detach().flatten()[0]),
                "batches": models[index][1],
                "python_sample": models[index][2],
                "numpy_sample": models[index][3],
            }
            for index, run in enumerate(result.report.runs)
        }

    def set_caller_rngs() -> None:
        random.seed(81)
        numpy.random.seed(82)
        torch.manual_seed(83)

    set_caller_rngs()
    python_state_before = random.getstate()
    numpy_state_before = numpy.random.get_state()
    torch_state_before = torch.random.get_rng_state().clone()
    cuda_states_before = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    first = run("seed-forward", [0.1, 0.01])
    assert random.getstate() == python_state_before
    numpy_state_after = numpy.random.get_state()
    assert numpy_state_after[0] == numpy_state_before[0]
    assert numpy.array_equal(numpy_state_after[1], numpy_state_before[1])
    assert numpy_state_after[2:] == numpy_state_before[2:]
    assert torch.equal(torch.random.get_rng_state(), torch_state_before)
    if cuda_states_before is not None:
        assert all(
            torch.equal(actual, expected)
            for actual, expected in zip(torch.cuda.get_rng_state_all(), cuda_states_before)
        )

    set_caller_rngs()
    second = run("seed-reverse", [0.01, 0.1])
    assert first.keys() == second.keys()
    for learning_rate in first:
        left, right = first[learning_rate], second[learning_rate]
        assert left["metric"] == right["metric"]
        assert left["initial_weight"] == right["initial_weight"]
        assert left["python_sample"] == right["python_sample"]
        assert left["numpy_sample"] == right["numpy_sample"]
        assert len(left["batches"]) == len(right["batches"])
        assert all(
            torch.equal(left_batch, right_batch)
            for left_batch, right_batch in zip(left["batches"], right["batches"])
        )


@pytest.mark.parametrize("seed", [-1, 2**63, True, 1.5])
def test_torch_autotrain_config_rejects_invalid_seed(seed) -> None:
    with pytest.raises(ValueError, match="seed must be an integer"):
        TorchAutoTrainConfig(seed=seed)
