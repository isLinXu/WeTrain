"""Tests for auxiliary-loss aggregation: protocol, aggregator, helpers."""

from __future__ import annotations

import pytest

pytest.importorskip("torch")

import pytest
import torch
from torch import nn

from wetrain.torch.auxiliary_losses import (
    AuxiliaryLossAggregator,
    AuxiliaryLossProvider,
    collect_auxiliary_losses,
    has_auxiliary_losses,
)

# ---------------------------------------------------------------------------
# Mock modules with auxiliary losses
# ---------------------------------------------------------------------------


class MockMoE(nn.Module):
    """Simulates an MoE module with load-balancing auxiliary loss."""

    def __init__(self, balance_loss: float = 0.1):
        super().__init__()
        self.linear = nn.Linear(8, 8)
        self._balance_loss = balance_loss

    def forward(self, x):
        return self.linear(x)

    def auxiliary_losses(self) -> dict[str, torch.Tensor]:
        return {"load_balance": torch.tensor(self._balance_loss)}


class MockContrastiveHead(nn.Module):
    """Simulates a contrastive regularizer producing auxiliary loss."""

    def __init__(self, reg_loss: float = 0.05):
        super().__init__()
        self.proj = nn.Linear(8, 4)
        self._reg_loss = reg_loss

    def forward(self, x):
        return self.proj(x)

    def auxiliary_losses(self) -> dict[str, torch.Tensor]:
        return {"contrastive_reg": torch.tensor(self._reg_loss)}


class MockBrokenModule(nn.Module):
    """Module whose auxiliary_losses() raises an exception."""

    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(8, 8)

    def forward(self, x):
        return self.linear(x)

    def auxiliary_losses(self):
        raise RuntimeError("broken!")


class MockNonDictAuxModule(nn.Module):
    """Module whose auxiliary_losses() returns a non-dict."""

    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(8, 8)

    def forward(self, x):
        return self.linear(x)

    def auxiliary_losses(self):
        return "not a dict"


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestAuxiliaryLossAggregator:
    def test_collect_no_auxiliary(self):
        model = nn.Linear(4, 4)
        agg = AuxiliaryLossAggregator()
        total, details = agg.collect(model)
        assert total.item() == 0.0
        assert details == {}

    def test_collect_single_auxiliary(self):
        model = MockMoE(balance_loss=0.2)
        agg = AuxiliaryLossAggregator(default_weight=0.1)
        total, details = agg.collect(model)
        assert abs(details["load_balance"] - 0.02) < 1e-6
        assert abs(total.item() - 0.02) < 1e-6

    def test_collect_multiple_auxiliary(self):
        model = nn.Sequential(MockMoE(balance_loss=0.3), MockContrastiveHead(reg_loss=0.1))
        agg = AuxiliaryLossAggregator(default_weight=0.1)
        total, details = agg.collect(model)
        assert "load_balance" in details
        assert "contrastive_reg" in details
        expected_total = 0.3 * 0.1 + 0.1 * 0.1
        assert abs(total.item() - expected_total) < 1e-6

    def test_collect_custom_weights(self):
        model = MockMoE(balance_loss=0.5)
        agg = AuxiliaryLossAggregator(weights={"load_balance": 0.01}, default_weight=0.1)
        total, details = agg.collect(model)
        assert abs(details["load_balance"] - 0.005) < 1e-6

    def test_collect_broken_module_skipped(self):
        model = MockBrokenModule()
        agg = AuxiliaryLossAggregator()
        total, details = agg.collect(model)
        assert total.item() == 0.0
        assert details == {}

    def test_collect_non_dict_skipped(self):
        model = MockNonDictAuxModule()
        agg = AuxiliaryLossAggregator()
        total, details = agg.collect(model)
        assert total.item() == 0.0
        assert details == {}

    def test_collect_from_outputs_dict_tensors(self):
        outputs = {
            "auxiliary_losses": {
                "load_balance": torch.tensor(0.1),
                "contrastive_reg": torch.tensor(0.05),
            }
        }
        agg = AuxiliaryLossAggregator(default_weight=0.1)
        total, details = agg.collect_from_outputs(outputs)
        assert "load_balance" in details
        assert "contrastive_reg" in details
        expected = 0.1 * 0.1 + 0.05 * 0.1
        assert abs(total.item() - expected) < 1e-6

    def test_collect_from_outputs_numeric(self):
        outputs = {
            "auxiliary_losses": {
                "reg": 0.2,
            }
        }
        agg = AuxiliaryLossAggregator(default_weight=0.5)
        total, details = agg.collect_from_outputs(outputs)
        assert abs(details["reg"] - 0.1) < 1e-6

    def test_collect_from_outputs_no_aux(self):
        agg = AuxiliaryLossAggregator()
        total, details = agg.collect_from_outputs({})
        assert total.item() == 0.0
        assert details == {}


class TestHasAuxiliaryLosses:
    def test_plain_model_false(self):
        model = nn.Linear(4, 4)
        assert has_auxiliary_losses(model) is False

    def test_model_with_aux_true(self):
        model = MockMoE()
        assert has_auxiliary_losses(model) is True

    def test_nested_model_true(self):
        model = nn.Sequential(MockMoE(), nn.ReLU())
        assert has_auxiliary_losses(model) is True


class TestCollectAuxiliaryLossesConvenience:
    def test_convenience_function(self):
        model = MockMoE(balance_loss=0.4)
        total, details = collect_auxiliary_losses(model, default_weight=0.1)
        assert abs(details["load_balance"] - 0.04) < 1e-6

    def test_convenience_with_weights(self):
        model = MockMoE(balance_loss=0.4)
        total, details = collect_auxiliary_losses(model, weights={"load_balance": 0.5})
        assert abs(details["load_balance"] - 0.2) < 1e-6


class TestAuxiliaryLossProviderProtocol:
    def test_instance_check(self):
        model = MockMoE()
        assert isinstance(model, AuxiliaryLossProvider)

    def test_plain_model_not_provider(self):
        model = nn.Linear(4, 4)
        assert not isinstance(model, AuxiliaryLossProvider)
