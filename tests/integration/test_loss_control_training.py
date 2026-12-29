"""Governed sample weighting matches native dense-label training trajectories."""
from __future__ import annotations

import copy

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from wetrain import HardSampleMiningAgent, InterventionPolicy, InterventionRule, TorchExperiment

pytestmark = [pytest.mark.integration, pytest.mark.torch]


@pytest.mark.parametrize('max_calls', [0, 1])
@pytest.mark.parametrize('optimizer_name', ['sgd', 'adamw'])
def test_governed_mining_matches_native_updates_with_changing_padding(tmp_path, max_calls, optimizer_name):
    torch.manual_seed(17)
    x = torch.randn(6, 2, 3)
    targets = torch.tensor([[0, 1, -100], [1, -100, -100],
                            [1, 0, 1], [0, 0, 0],
                            [0, -100, -100], [0, 0, -100]])
    model = nn.Conv1d(2, 2, 1)
    native = copy.deepcopy(model)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor([1., 3.]), label_smoothing=0.1)
    summed = nn.CrossEntropyLoss(weight=criterion.weight, label_smoothing=0.1, reduction='none')
    factory = torch.optim.SGD if optimizer_name == 'sgd' else torch.optim.AdamW
    kwargs = {'lr': 0.03, 'momentum': 0.9} if optimizer_name == 'sgd' else {'lr': 0.03, 'weight_decay': 0.02}
    native_optimizer = factory(native.parameters(), **kwargs)
    managed_optimizer = factory(model.parameters(), **kwargs)
    native_losses = []
    for index, mass in enumerate((7., 10., 3.)):
        batch = slice(index * 2, index * 2 + 2)
        native_optimizer.zero_grad(set_to_none=True)
        prediction = native(x[batch])
        if max_calls and index > 0:
            raw = summed(prediction, targets[batch])
            hardness = raw.detach().mean(dim=1)
            weights = torch.where(hardness > hardness.mean(), 2., 1.)
            loss = (raw * weights[:, None]).sum() / mass
        else:
            loss = criterion(prediction, targets[batch])
        native_losses.append(float(loss.detach()))
        loss.backward()
        native_optimizer.step()

    exp = (TorchExperiment('dense-mining').artifacts(tmp_path)
           .torch(model=model, optimizer=managed_optimizer,
                  dataloader=DataLoader(TensorDataset(x, targets), batch_size=2), loss_fn=criterion)
           .goal(max_steps=3)
           .interventions(InterventionPolicy({'set_hard_sample_weight': InterventionRule(max_calls=max_calls)}))
           .agent(HardSampleMiningAgent(trigger_loss=0., hard_sample_weight=2.)))
    result = exp.run()
    assert result.state.step == 3
    assert exp.torch_adapter._hard_sample_weight == (2. if max_calls else 1.)
    recorded = [value for _, value in result.state.history['metrics.loss']]
    assert recorded == pytest.approx(native_losses, rel=2e-6, abs=1e-7)
    for actual, expected in zip(model.parameters(), native.parameters(), strict=True):
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(actual.grad, expected.grad)
        for key, expected_value in native_optimizer.state[expected].items():
            actual_value = managed_optimizer.state[actual][key]
            if isinstance(expected_value, torch.Tensor):
                torch.testing.assert_close(actual_value, expected_value)
            else:
                assert actual_value == expected_value
