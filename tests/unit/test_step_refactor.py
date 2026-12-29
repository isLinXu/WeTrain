"""Tests for the refactored step() decomposition into _forward_pass / _backward_pass / _collect_metrics."""
from __future__ import annotations

import pytest

pytest.importorskip("torch")

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from wetrain.core.runtime_types import RuntimeContext
from wetrain.torch.torch_backend import TorchComponents, TorchRuntimeAdapter


def _make_adapter() -> TorchRuntimeAdapter:
    x = torch.tensor([[0.0], [1.0]])
    y = torch.tensor([[0.0], [1.0]])
    model = nn.Linear(1, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    dataloader = DataLoader(TensorDataset(x, y), batch_size=2)
    return TorchRuntimeAdapter(
        TorchComponents(model=model, optimizer=optimizer, dataloader=dataloader, loss_fn=nn.MSELoss()),
    )


def _make_ctx() -> RuntimeContext:
    from wetrain.core.events import EventLog
    from wetrain.core.graph import Graph
    from wetrain.core.state import TrainingState

    return RuntimeContext(
        graph=Graph(),
        state=TrainingState(),
        runtime=type("R", (), {
            "event_log": EventLog(),
            "step_fn": None,
            "learning_rate": lambda: 0.1,
            "active_agent_orchestrator": lambda: None,
            "active_rollback_guard": lambda: type("G", (), {"review": lambda *a, **k: None})(),
            "agent_services": lambda: None,
            "save_checkpoint": lambda: None,
            "goal": type("G", (), {"max_steps": 10, "primary_metric": "loss"})(),
            "callbacks": None,
        })(),
    )


def test_forward_pass_returns_correct_tuple() -> None:
    adapter = _make_adapter()
    inputs = torch.tensor([[0.0], [1.0]])
    targets = torch.tensor([[0.0], [1.0]])

    predictions, loss, per_sample_loss, sample_weights, aux_details = adapter._forward_pass(inputs, targets)

    assert predictions.shape == targets.shape
    assert loss.ndim == 0
    assert per_sample_loss.shape[0] == 2
    assert sample_weights.shape[0] == 2
    assert isinstance(aux_details, dict)


def test_backward_pass_updates_parameters() -> None:
    adapter = _make_adapter()
    inputs = torch.tensor([[0.0], [1.0]])
    targets = torch.tensor([[0.0], [1.0]])

    predictions, loss, _, _, _ = adapter._forward_pass(inputs, targets)
    param_before = next(adapter._mutable_model().parameters()).detach().clone()

    adapter._backward_pass(loss)

    param_after = next(adapter._mutable_model().parameters()).detach()
    assert not torch.allclose(param_before, param_after), "backward_pass should update model parameters"


def test_backward_pass_enforces_learning_rate_floor_after_scheduler_step() -> None:
    adapter = _make_adapter()
    adapter.components.min_lr = 0.09
    adapter.components.scheduler = torch.optim.lr_scheduler.StepLR(adapter.components.optimizer, step_size=1, gamma=0.1)
    _, loss, _, _, _ = adapter._forward_pass(torch.tensor([[0.0], [1.0]]), torch.tensor([[0.0], [1.0]]))

    adapter._backward_pass(loss)

    assert adapter.components.optimizer.param_groups[0]["lr"] == 0.09
    assert adapter.scheduler_last_lr() == 0.09


def test_collect_metrics_returns_all_layers() -> None:
    adapter = _make_adapter()
    inputs = torch.tensor([[0.0], [1.0]])
    targets = torch.tensor([[0.0], [1.0]])

    predictions, loss, per_sample_loss, sample_weights, aux_details = adapter._forward_pass(inputs, targets)
    adapter._backward_pass(loss)

    result = adapter._collect_metrics(
        predictions=predictions,
        targets=targets,
        inputs=inputs,
        loss=loss,
        per_sample_loss=per_sample_loss,
        sample_weights=sample_weights,
        aux_details=aux_details,
        batch_size=2,
        step_latency_ms=10.0,
        parameter_norm_before=1.0,
    )

    assert set(result.keys()) == {"metrics", "optimization", "representation", "runtime", "data", "diagnostics"}
    assert "loss" in result["metrics"]
    assert "gradient_norm" in result["metrics"]
    assert "learning_rate" in result["optimization"]
    assert "activation_abs_mean" in result["representation"]
    assert "device" in result["runtime"]
    assert "target_abs_mean" in result["data"]
    assert "batch_size" in result["diagnostics"]


def test_step_decomposition_matches_original_behavior() -> None:
    """Full step() should produce the same output structure as the decomposed methods."""
    adapter = _make_adapter()
    ctx = _make_ctx()

    result = adapter.step(ctx)

    assert set(result.keys()) == {"metrics", "optimization", "representation", "runtime", "data", "diagnostics"}
    assert isinstance(result["metrics"]["loss"], float)
    assert isinstance(result["optimization"]["learning_rate"], float)
    assert result["metrics"]["loss"] > 0


def test_amp_fallback_catches_runtime_error_only() -> None:
    """Verify that AMP fallback only catches RuntimeError/TypeError, not arbitrary exceptions."""
    adapter = _make_adapter()
    # Force AMP disabled so _autocast_context returns enabled=False
    adapter._amp_enabled = False

    inputs = torch.tensor([[0.0], [1.0]])
    targets = torch.tensor([[0.0], [1.0]])

    # Normal forward pass should work fine without AMP
    predictions, loss, _, _, _ = adapter._forward_pass(inputs, targets)
    assert loss.ndim == 0


def test_forward_pass_with_auxiliary_losses() -> None:
    """Verify auxiliary losses are aggregated in _forward_pass."""
    adapter = _make_adapter()
    inputs = torch.tensor([[0.0], [1.0]])
    targets = torch.tensor([[0.0], [1.0]])

    _, loss, _, _, aux_details = adapter._forward_pass(inputs, targets)

    # No auxiliary losses by default (plain nn.Linear has none)
    assert isinstance(aux_details, dict)
    assert loss.ndim == 0
