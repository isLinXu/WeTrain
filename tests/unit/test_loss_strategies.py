"""Unit tests for ClippedLossStrategy and FocalWeightedLossStrategy."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
from torch import nn  # noqa: E402

from wetrain.torch import (  # noqa: E402
    ClippedLossStrategy,
    FocalWeightedLossStrategy,
)


def test_clipped_loss_strategy_caps_outliers_and_preserves_reduction() -> None:
    loss_fn = nn.MSELoss()
    preds = torch.tensor([0.0, 10.0, 1.0], requires_grad=True)
    targets = torch.tensor([0.0, 0.0, 0.0])
    strat = ClippedLossStrategy(max_loss=4.0)

    per_sample = strat.per_sample_loss(loss_fn, preds, targets)
    assert torch.allclose(per_sample, torch.tensor([0.0, 4.0, 1.0]))
    assert loss_fn.reduction == "mean"

    reduced = strat.reduce_loss(loss_fn, preds, targets, per_sample, torch.ones(3))
    assert pytest.approx(reduced.item(), abs=1e-6) == 5.0 / 3.0


def test_clipped_loss_strategy_validates_bounds() -> None:
    with pytest.raises(ValueError, match="max_loss"):
        ClippedLossStrategy(max_loss=0.0)
    with pytest.raises(ValueError, match="min_loss"):
        ClippedLossStrategy(max_loss=2.0, min_loss=3.0)


def test_focal_weighted_loss_strategy_downweights_easy_examples() -> None:
    loss_fn = nn.CrossEntropyLoss()
    logits = torch.tensor([[10.0, -10.0], [0.0, 0.0]], requires_grad=True)
    targets = torch.tensor([0, 0])
    strat = FocalWeightedLossStrategy(gamma=2.0)

    per_sample = strat.per_sample_loss(loss_fn, logits, targets)
    assert per_sample.shape == (2,)
    # Very confident correct sample (index 0) is heavily down-weighted relative to uncertain sample (index 1).
    assert per_sample[0].item() < 1e-6
    assert per_sample[1].item() > 0.1
    assert loss_fn.reduction == "mean"

    with pytest.raises(ValueError, match="gamma"):
        FocalWeightedLossStrategy(gamma=-0.5)
