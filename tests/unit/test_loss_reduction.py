"""Native scalar objectives, gradients and updates are the reduction oracle."""
from __future__ import annotations

import pytest

pytest.importorskip("torch")

import copy

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from wetrain import CallableLossStrategy, DefaultLossStrategy, ReducingLossStrategy
from wetrain.torch.torch_adapter import TorchComponents, TorchRuntimeAdapter


def adapter(model, x, y, criterion, **kwargs):
    return TorchRuntimeAdapter(TorchComponents(
        model=model, optimizer=torch.optim.SGD(model.parameters(), lr=0.03, momentum=0.9),
        dataloader=DataLoader(TensorDataset(x, y), batch_size=len(x)), loss_fn=criterion, **kwargs,
    ))


def compare_step(x, y, model, criterion, reference=None, **kwargs):
    native = copy.deepcopy(model)
    native_optimizer = torch.optim.SGD(native.parameters(), lr=0.03, momentum=0.9)
    predictions = native(x)
    loss = reference(predictions) if reference else criterion(predictions, y)
    if loss.ndim:
        loss = loss.mean()  # Explicit compatibility contract for reduction='none'.
    loss.backward()
    native_optimizer.step()
    runtime = adapter(model, x, y, criterion, **kwargs)
    result = runtime.step(None)
    assert result['metrics']['loss'] == pytest.approx(float(loss.detach()), rel=2e-6, abs=1e-7)
    for actual, expected in zip(model.parameters(), native.parameters(), strict=True):
        torch.testing.assert_close(actual.grad, expected.grad)
        torch.testing.assert_close(actual, expected)
    return runtime


@pytest.mark.parametrize('kind,spatial,weighted,ignored,smoothing,reduction', [
    ('ce', False, False, True, 0., 'mean'),
    ('ce', False, True, False, 0., 'mean'),
    ('ce', False, True, True, 0.2, 'mean'),
    ('ce', True, False, True, 0., 'mean'),
    ('ce', True, True, True, 0., 'mean'),
    ('ce', True, True, True, 0.2, 'mean'),
    ('ce', True, True, True, 0.2, 'sum'),
    ('ce', True, True, True, 0.2, 'none'),
    ('nll', False, True, True, 0., 'mean'),
    ('nll', True, True, True, 0., 'mean'),
    ('nll', True, True, True, 0., 'sum'),
])
def test_index_losses_match_native_loss_gradients_and_updates(kind, spatial, weighted, ignored, smoothing, reduction):
    torch.manual_seed(7)
    shape = (3, 4, 2, 3) if spatial else (3, 4)
    x = torch.randn(shape)
    y = torch.randint(0, 3, (3, 2, 3) if spatial else (3,))
    if ignored:
        y[0] = -100
    model = nn.Conv2d(4, 3, 1) if spatial else nn.Linear(4, 3)
    weights = torch.tensor([1., 3., 0.5]) if weighted else None
    if kind == 'nll':
        model = nn.Sequential(model, nn.LogSoftmax(dim=1))
        criterion = nn.NLLLoss(weight=weights, reduction=reduction)
    else:
        criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=smoothing, reduction=reduction)
    compare_step(x, y, model, criterion)
    assert criterion.reduction == reduction


@pytest.mark.parametrize('spatial', [False, True])
@pytest.mark.parametrize('reduction', ['mean', 'sum'])
def test_soft_label_cross_entropy_preserves_probabilities(spatial, reduction):
    torch.manual_seed(8)
    x = torch.randn((3, 4, 5) if spatial else (3, 4))
    y = torch.randn((3, 3, 5) if spatial else (3, 3)).softmax(dim=1)
    model = nn.Conv1d(4, 3, 1) if spatial else nn.Linear(4, 3)
    compare_step(x, y, model, nn.CrossEntropyLoss(weight=torch.tensor([1., 2., 0.5]),
                                                label_smoothing=0.15, reduction=reduction))


@pytest.mark.parametrize('kind,reduction', [('mse', 'mean'), ('mse', 'sum'), ('l1', 'sum'),
                                           ('bce', 'mean'), ('bce', 'sum'), ('kl', 'mean'),
                                           ('kl', 'sum'), ('kl', 'batchmean')])
def test_other_native_reductions_keep_their_scale(kind, reduction):
    torch.manual_seed(9)
    x = torch.randn(3, 4)
    y = torch.rand(3, 3)
    model = nn.Linear(4, 3)
    if kind == 'kl':
        model = nn.Sequential(model, nn.LogSoftmax(dim=1))
        y = y.softmax(dim=1)
        criterion = nn.KLDivLoss(reduction=reduction)
    elif kind == 'bce':
        criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([1., 2., 3.]), reduction=reduction)
    else:
        criterion = (nn.MSELoss if kind == 'mse' else nn.L1Loss)(reduction=reduction)
    compare_step(x, y, model, criterion)


@pytest.mark.parametrize('reduction', ['mean', 'sum'])
def test_sample_weights_multiply_numerator_without_changing_effective_token_mass(reduction):
    torch.manual_seed(10)
    x = torch.randn(3, 2, 3)
    y = torch.tensor([[0, 1, -100], [1, -100, -100], [-100, -100, -100]])
    # Valid class-weight mass = 1 + 3 + 3 = 7, not 9 tokens or sum(sample weights).
    criterion = nn.CrossEntropyLoss(weight=torch.tensor([1., 3.]), label_smoothing=0.2, reduction=reduction)
    sample_weights = torch.tensor([0.5, 2., 4.])
    calls = []

    def weighting(predictions, targets, per_sample):
        assert not predictions.requires_grad and not per_sample.requires_grad
        calls.append(per_sample)
        return sample_weights

    def oracle(predictions):
        scalar_sum = nn.CrossEntropyLoss(weight=criterion.weight, label_smoothing=0.2, reduction='sum')
        weighted_sum = sum(sample_weights[i] * scalar_sum(predictions[i:i+1], y[i:i+1]) for i in range(3))
        return weighted_sum / 7 if reduction == 'mean' else weighted_sum

    compare_step(x, y, nn.Conv1d(2, 2, 1), criterion, reference=oracle, sample_weight_fn=weighting)
    assert len(calls) == 1


def test_hard_sample_weighting_uses_correct_native_denominator():
    x = torch.eye(3)
    y = torch.tensor([0, 1, -100])
    model = nn.Linear(3, 2, bias=False)
    nn.init.zeros_(model.weight)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor([1., 3.]))
    # Unreduced losses [log(2), 3*log(2), 0] -> only example 1 is hard.
    def reference(pred):
        summed = nn.CrossEntropyLoss(weight=criterion.weight, reduction='sum')
        return (summed(pred[:1], y[:1]) + 2 * summed(pred[1:2], y[1:2])) / 4
    native = copy.deepcopy(model)
    expected = reference(native(x))
    expected.backward()
    runtime = adapter(model, x, y, criterion)
    runtime.set_hard_sample_weight(2.)
    _, actual, _, weights, _ = runtime._forward_pass(x, y)
    actual.backward()
    torch.testing.assert_close(weights, torch.tensor([1., 2., 1.]))
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(model.weight.grad, native.weight.grad)


@pytest.mark.parametrize('kind', ['ce', 'nll'])
def test_all_ignored_preserves_native_nan_loss_and_zero_gradients(kind):
    x = torch.eye(2)
    y = torch.full((2,), -100, dtype=torch.long)
    model = nn.Linear(2, 2)
    criterion = nn.CrossEntropyLoss() if kind == 'ce' else nn.NLLLoss()
    if kind == 'nll':
        model = nn.Sequential(model, nn.LogSoftmax(dim=1))
    native = copy.deepcopy(model)
    expected = criterion(native(x), y)
    expected.backward()
    runtime = adapter(model, x, y, criterion)
    _, loss, _, _, _ = runtime._forward_pass(x, y)
    loss.backward()
    assert torch.isnan(expected) and torch.isnan(loss)
    for actual, ref in zip(model.parameters(), native.parameters(), strict=True):
        torch.testing.assert_close(actual.grad, ref.grad)
        assert bool(torch.all(actual.grad == 0))


def test_zero_denominator_with_nonunit_sample_weights_is_explicitly_rejected():
    x, y = torch.eye(2), torch.full((2,), -100, dtype=torch.long)
    runtime = adapter(nn.Linear(2, 2), x, y, nn.CrossEntropyLoss(), sample_weight_fn=lambda *args: [2., 1.])
    before = copy.deepcopy(runtime.components.model.state_dict())
    with pytest.raises(ValueError, match='zero native normalization'):
        runtime.step(None)
    for name, value in runtime.components.model.state_dict().items():
        torch.testing.assert_close(value, before[name])


def test_custom_reducer_receives_unflattened_losses_and_can_define_a_mask():
    x = torch.tensor([[1., 2.], [3., 4.]])
    y = torch.zeros(2, 2)
    mask = torch.tensor([[1., 1.], [1., 0.]])

    class MaskedLoss:
        def per_sample_loss(self, loss_fn, predictions, targets):
            return (predictions - targets).square()

        def reduce_loss(self, loss_fn, predictions, targets, losses, sample_weights):
            assert losses.shape == (2, 2)
            return (losses * mask * sample_weights[:, None]).sum() / mask.sum()

    strategy = MaskedLoss()
    assert isinstance(strategy, ReducingLossStrategy)
    compare_step(x, y, nn.Linear(2, 2), nn.MSELoss(), loss_strategy=strategy,
                 reference=lambda p: ((p - y).square() * mask).sum() / 3)


def test_legacy_callable_strategy_still_owns_its_batch_mean():
    x = torch.eye(2)
    y = torch.zeros(2, 2)
    strategy = CallableLossStrategy(lambda loss_fn, p, t: 2 * (p - t).abs())
    assert not isinstance(strategy, ReducingLossStrategy)
    compare_step(x, y, nn.Linear(2, 2), nn.MSELoss(reduction='sum'), loss_strategy=strategy,
                 reference=lambda p: 2 * (p - y).abs().mean())


@pytest.mark.parametrize('value', [1., torch.ones(2)])
def test_custom_reducer_must_return_scalar_tensor(value):
    class Invalid(DefaultLossStrategy):
        def reduce_loss(self, *args):
            return value

    x, y = torch.eye(2), torch.zeros(2, 2)
    runtime = adapter(nn.Linear(2, 2), x, y, nn.MSELoss(), loss_strategy=Invalid())
    with pytest.raises(ValueError, match='scalar Tensor'):
        runtime.step(None)


def test_cross_entropy_subclass_forward_and_native_dtype_validation_are_honored():
    class CustomCE(nn.CrossEntropyLoss):
        calls = 0

        def forward(self, predictions, targets):
            self.calls += 1
            return 2 * super().forward(predictions, targets)

    criterion = CustomCE()
    x, y = torch.eye(2), torch.tensor([0, 1])
    compare_step(x, y, nn.Linear(2, 2), criterion)
    assert criterion.calls == 2  # Once for native reference, once for managed.
    with pytest.raises(RuntimeError):
        DefaultLossStrategy().per_sample_loss(criterion, torch.randn(2, 2), y.float())
    assert criterion.reduction == 'mean'


@pytest.mark.parametrize('padding', [1, 7])
def test_ignored_padding_does_not_change_loss_or_gradient_scale(padding):
    torch.manual_seed(11)
    x = torch.randn(2, 3, 3, dtype=torch.float64)
    y = torch.tensor([[0, 1, 1], [0, -100, -100]])
    model = nn.Conv1d(3, 2, 1).double()
    criterion = nn.CrossEntropyLoss(weight=torch.tensor([1., 3.], dtype=torch.float64), label_smoothing=0.2)
    expected = criterion(model(x), y)
    expected.backward()
    padded_x = torch.cat([x, torch.randn(2, 3, padding, dtype=x.dtype)], dim=-1)
    padded_y = torch.cat([y, torch.full((2, padding), -100, dtype=y.dtype)], dim=-1)
    managed = copy.deepcopy(model)
    managed.zero_grad()
    runtime = adapter(managed, padded_x, padded_y, criterion)
    _, loss, _, _, _ = runtime._forward_pass(padded_x, padded_y)
    loss.backward()
    torch.testing.assert_close(loss, expected)
    for a, b in zip(managed.parameters(), model.parameters(), strict=True):
        torch.testing.assert_close(a.grad, b.grad)


def test_cpu_autocast_preserves_native_weighted_masked_cross_entropy():
    torch.manual_seed(12)
    x, y = torch.randn(3, 4), torch.tensor([0, 1, -100])
    model = nn.Linear(4, 3)
    native = copy.deepcopy(model)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor([1., 3., 2.]), label_smoothing=0.1)
    with torch.autocast('cpu', dtype=torch.bfloat16):
        expected = criterion(native(x), y)
    expected.backward()
    runtime = adapter(model, x, y, criterion, use_amp=True)
    _, loss, _, _, _ = runtime._forward_pass(x, y)
    loss.backward()
    torch.testing.assert_close(loss, expected)
    for a, b in zip(model.parameters(), native.parameters(), strict=True):
        torch.testing.assert_close(a.grad, b.grad)
