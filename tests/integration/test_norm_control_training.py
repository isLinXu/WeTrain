"""Real CPU low-precision and sparse training with native update references."""
from __future__ import annotations

import copy
import math

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from wetrain import GradientHealthAgent, InterventionPolicy, TorchExperiment
from wetrain.torch.torch_adapter import TorchComponents, TorchRuntimeAdapter

pytestmark = [pytest.mark.integration, pytest.mark.torch]


@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16])
@pytest.mark.parametrize('magnitude', [300., 600.])
def test_finite_gradient_only_triggers_guard_when_it_exceeds_threshold(tmp_path, dtype, magnitude):
    x = torch.full((3, 1), magnitude, dtype=dtype)
    y = torch.zeros_like(x)
    model = nn.Linear(1, 1, bias=False).to(dtype=dtype)
    nn.init.ones_(model.weight)
    native = copy.deepcopy(model)
    optimizer = torch.optim.SGD(native.parameters(), lr=0.001)
    criterion = nn.L1Loss()
    expected_losses = []
    for step in range(3):
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(native(x[step:step+1]), y[step:step+1])
        expected_losses.append(float(loss.detach()))
        loss.backward()
        optimizer.step()
        if magnitude > 500 and step == 0:
            optimizer.param_groups[0]['lr'] = 0.0005
    managed_optimizer = torch.optim.SGD(model.parameters(), lr=0.001)
    exp = (TorchExperiment('norm-control').artifacts(tmp_path)
           .torch(model=model, optimizer=managed_optimizer,
                  dataloader=DataLoader(TensorDataset(x, y), batch_size=1), loss_fn=criterion)
           .goal(max_steps=3).interventions(InterventionPolicy.learning_rate(max_calls=1))
           .agent(GradientHealthAgent(max_gradient_norm=500.)))
    result = exp.run()
    assert result.state.step == 3
    assert [value for _, value in result.state.history['metrics.gradient_norm']] == [magnitude] * 3
    assert [value for _, value in result.state.history['metrics.loss']] == pytest.approx(expected_losses)
    assert managed_optimizer.param_groups[0]['lr'] == (0.001 if magnitude <= 500 else 0.0005)
    assert ('gradient_health_action' in result.state.diagnostics) == (magnitude > 500)
    torch.testing.assert_close(model.weight, native.weight, rtol=0, atol=0)
    torch.testing.assert_close(model.weight.grad, native.weight.grad, rtol=0, atol=0)
    assert result.state.metrics['parameter_norm'] == pytest.approx(abs(float(model.weight.item())))
    assert math.isfinite(result.state.optimization['parameter_update_magnitude'])


@pytest.mark.parametrize('dtype', [torch.float16, torch.float32])
def test_sparse_embedding_gradients_match_native_without_changing_optimizer_inputs(dtype):
    x = torch.tensor([1, 1, 3])
    y = torch.zeros(3, 2, dtype=dtype)
    model = nn.Embedding(5, 2, sparse=True).to(dtype=dtype)
    nn.init.ones_(model.weight)
    native = copy.deepcopy(model)
    optimizer = torch.optim.SGD(native.parameters(), lr=0.1)
    nn.L1Loss()(native(x), y).backward()
    grad = native.weight.grad.detach().clone()
    expected_norm = math.hypot(*grad.double().to_dense().flatten().tolist())
    optimizer.step()
    adapter = TorchRuntimeAdapter(TorchComponents(
        model=model, optimizer=torch.optim.SGD(model.parameters(), lr=0.1),
        dataloader=DataLoader(TensorDataset(x, y), batch_size=3), loss_fn=nn.L1Loss(),
    ))
    report = adapter.step(None)
    assert report['metrics']['gradient_norm'] == pytest.approx(expected_norm, rel=2.e-6)
    assert model.weight.grad.is_sparse
    assert not model.weight.grad.is_coalesced()
    torch.testing.assert_close(model.weight.grad._indices(), grad._indices())
    torch.testing.assert_close(model.weight.grad._values(), grad._values())
    torch.testing.assert_close(model.weight, native.weight, rtol=0, atol=0)
