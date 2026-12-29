"""Tests for the WeTrain decorator API."""

from __future__ import annotations

from typing import Any

import pytest

from wetrain.ops.decorators import autotrain, observe


def test_observe_decorator_basic() -> None:
    @observe(experiment_name="decorator-test", primary_metric="loss", max_steps=5)
    def train_step(wetrain_bridge: Any, x: float) -> dict[str, Any]:
        return {"metrics": {"loss": x}}

    for i in range(1, 5):
        train_step(i * 0.1)

    bridge = train_step._wetrain_bridge  # type: ignore[attr-defined]
    assert bridge.state.step == 4
    assert bridge.state.status == "running"


def test_observe_decorator_with_agents() -> None:
    from wetrain.agents import AdaptiveLRAgent

    @observe(
        experiment_name="agent-decorator-test",
        primary_metric="loss",
        max_steps=10,
        agents=[AdaptiveLRAgent(patience=3)],
    )
    def train_step(wetrain_bridge: Any, x: float) -> dict[str, Any]:
        return {"metrics": {"loss": x}}

    for i in range(1, 10):
        train_step(1.0)

    bridge = train_step._wetrain_bridge  # type: ignore[attr-defined]
    assert bridge.state.step == 9
    assert bridge.state.status == "running"


def test_observe_decorator_stop_signal() -> None:
    @observe(experiment_name="stop-test", primary_metric="loss", max_steps=3)
    def train_step(wetrain_bridge: Any, x: float) -> dict[str, Any]:
        return {"metrics": {"loss": x}}

    for i in range(1, 3):
        train_step(i * 0.1)

    # After max_steps, the next call should raise
    with pytest.raises(RuntimeError, match="WeTrain stop signal"):
        train_step(0.5)


@pytest.mark.torch
def test_autotrain_decorator() -> Any:
    pytest.importorskip("torch")
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset

    @autotrain(experiment_name="autotrain-decorator", candidate_learning_rates=[0.1], max_steps=5, device="cpu")
    def build_training() -> Any:
        model = nn.Linear(2, 1)
        dataloader = DataLoader(
            TensorDataset(torch.tensor([[1.0, 2.0]]), torch.tensor([[1.0]])),
            batch_size=1,
        )
        return model, dataloader, nn.MSELoss()

    result = build_training()
    assert result.device == "cpu"
    assert result.best_run is not None or result.report is not None


@pytest.mark.torch
@pytest.mark.parametrize("rates", [[0.1, 0.01], [0.01, 0.1]])
def test_autotrain_builds_one_fresh_bundle_per_candidate(tmp_path, monkeypatch, rates) -> None:
    torch = pytest.importorskip("torch")
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset

    monkeypatch.chdir(tmp_path)
    models, losses, starts, used_losses = [], [], [], []

    class PairedLoss(nn.MSELoss):
        def forward(self, prediction, target):
            used_losses.append(self)
            return super().forward(prediction, target)

    @autotrain(candidate_learning_rates=rates, max_steps=1, device="cpu")
    def build(value):
        model = nn.Linear(1, 1, bias=False)
        with torch.no_grad():
            model.weight.fill_(value)
        model.register_forward_pre_hook(lambda module, args: starts.append(module.weight.detach().item()))
        loss = PairedLoss()
        models.append(model)
        losses.append(loss)
        loader = DataLoader(TensorDataset(torch.ones(2, 1), torch.ones(2, 1)), batch_size=2)
        return model, loader, loss

    result = build(0.0)
    assert len(models) == 2
    assert models[0] is not models[1]
    assert used_losses == losses
    assert starts == [0.0, 0.0]
    assert [run.metric for run in result.report.runs] == [1.0, 1.0]
    assert all(model.weight.item() > 0 for model in models)


@pytest.mark.torch
def test_observe_terminal_reentry_cannot_update_weights() -> None:
    torch = pytest.importorskip("torch")
    weight = torch.nn.Parameter(torch.tensor(1.0))
    optimizer = torch.optim.SGD([weight], lr=0.1)
    calls = []

    @observe(max_steps=1)
    def step(bridge):
        calls.append(1)
        optimizer.zero_grad()
        loss = weight.square()
        loss.backward()
        optimizer.step()
        return {"loss": loss.item()}

    with pytest.raises(RuntimeError, match="max_steps_reached"):
        step()
    after = weight.detach().clone()
    with pytest.raises(RuntimeError, match="max_steps_reached"):
        step()
    assert torch.equal(weight, after)
    assert calls == [1]
    assert step._wetrain_bridge.state.step == 1


@pytest.mark.parametrize("status", ["stopped_by_operator", "failed", "error"])
def test_observe_rejects_preexisting_stop(status) -> None:
    calls = []

    @observe(max_steps=10)
    def step(bridge):
        calls.append(1)
        return {"loss": 1.0}

    step._wetrain_bridge.state.status = status
    with pytest.raises(RuntimeError, match="WeTrain stop signal"):
        step()
    assert calls == []


def test_observe_rejects_restore_failure_before_user_code() -> None:
    calls = []

    @observe()
    def step(bridge):
        calls.append(1)

    # A failed native restore may leave partial model changes even if status is reset.
    step._wetrain_bridge._checkpoint_restore_failed = True
    with pytest.raises(RuntimeError):
        step()
    assert calls == []
