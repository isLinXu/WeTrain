"""Tests for ArchitectureResolver: route-table + strategy pattern."""

from __future__ import annotations

import pytest

pytest.importorskip("torch")

import pytest
import torch
from torch import nn

from wetrain.architecture_resolver import ArchitectureResolver

# ---------------------------------------------------------------------------
# Model extraction tests
# ---------------------------------------------------------------------------


class TestModelExtraction:
    """Verify that the route-table produces identical results to the old if-elif."""

    def test_linear(self):
        m = nn.Linear(10, 5, bias=True)
        result = ArchitectureResolver.extract_model_kwargs(m)
        assert result == {"in_features": 10, "out_features": 5, "bias": True}

    def test_linear_no_bias(self):
        m = nn.Linear(10, 5, bias=False)
        result = ArchitectureResolver.extract_model_kwargs(m)
        assert result["bias"] is False

    def test_relu(self):
        m = nn.ReLU(inplace=True)
        result = ArchitectureResolver.extract_model_kwargs(m)
        assert result == {"inplace": True}

    def test_tanh(self):
        result = ArchitectureResolver.extract_model_kwargs(nn.Tanh())
        assert result == {}

    def test_sigmoid(self):
        result = ArchitectureResolver.extract_model_kwargs(nn.Sigmoid())
        assert result == {}

    def test_leaky_relu(self):
        m = nn.LeakyReLU(negative_slope=0.15, inplace=True)
        result = ArchitectureResolver.extract_model_kwargs(m)
        assert result == {"negative_slope": 0.15, "inplace": True}

    def test_gelu(self):
        m = nn.GELU(approximate="tanh")
        result = ArchitectureResolver.extract_model_kwargs(m)
        assert result == {"approximate": "tanh"}

    def test_dropout(self):
        m = nn.Dropout(p=0.3, inplace=False)
        result = ArchitectureResolver.extract_model_kwargs(m)
        assert result == {"p": 0.3, "inplace": False}

    def test_embedding(self):
        m = nn.Embedding(100, 32, padding_idx=0)
        result = ArchitectureResolver.extract_model_kwargs(m)
        assert result["num_embeddings"] == 100
        assert result["embedding_dim"] == 32
        assert result["padding_idx"] == 0

    def test_flatten(self):
        m = nn.Flatten(start_dim=1, end_dim=-1)
        result = ArchitectureResolver.extract_model_kwargs(m)
        assert result == {"start_dim": 1, "end_dim": -1}

    def test_layer_norm(self):
        m = nn.LayerNorm(64, eps=1e-5, elementwise_affine=True, bias=True)
        result = ArchitectureResolver.extract_model_kwargs(m)
        assert result["normalized_shape"] == (64,)
        assert result["eps"] == 1e-5
        assert result["elementwise_affine"] is True

    def test_conv2d(self):
        m = nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1, bias=False)
        result = ArchitectureResolver.extract_model_kwargs(m)
        assert result["in_channels"] == 3
        assert result["out_channels"] == 16
        assert result["bias"] is False

    def test_batch_norm2d(self):
        m = nn.BatchNorm2d(32, eps=1e-4, affine=True, track_running_stats=True)
        result = ArchitectureResolver.extract_model_kwargs(m)
        assert result["num_features"] == 32
        assert result["eps"] == 1e-4

    def test_max_pool2d(self):
        m = nn.MaxPool2d(kernel_size=2, stride=2)
        result = ArchitectureResolver.extract_model_kwargs(m)
        assert result["kernel_size"] == 2
        assert result["stride"] == 2

    def test_avg_pool2d(self):
        m = nn.AvgPool2d(kernel_size=3, stride=1, padding=1)
        result = ArchitectureResolver.extract_model_kwargs(m)
        assert result["kernel_size"] == 3

    def test_sequential(self):
        m = nn.Sequential(nn.Linear(4, 8), nn.ReLU())
        result = ArchitectureResolver.extract_model_kwargs(m)
        assert result == {}

    def test_unsupported_raises(self):
        class CustomModule(nn.Module):
            def forward(self, x):
                return x

        with pytest.raises(ValueError, match="does not yet support model type"):
            ArchitectureResolver.extract_model_kwargs(CustomModule())

    def test_custom_registration(self):
        class MyLayer(nn.Module):
            def __init__(self, dim: int):
                super().__init__()
                self.dim = dim

            def forward(self, x):
                return x

        def my_extractor(m):
            return {"dim": m.dim}

        ArchitectureResolver.register_model(MyLayer, my_extractor)
        result = ArchitectureResolver.extract_model_kwargs(MyLayer(64))
        assert result == {"dim": 64}

        # Cleanup: remove custom registration
        del ArchitectureResolver._model_extractors[MyLayer]


# ---------------------------------------------------------------------------
# Loss extraction tests
# ---------------------------------------------------------------------------


class TestLossExtraction:
    def test_mse_loss(self):
        result = ArchitectureResolver.extract_loss_kwargs(nn.MSELoss(reduction="mean"))
        assert result == {"reduction": "mean"}

    def test_l1_loss(self):
        result = ArchitectureResolver.extract_loss_kwargs(nn.L1Loss(reduction="sum"))
        assert result == {"reduction": "sum"}

    def test_smooth_l1_loss(self):
        result = ArchitectureResolver.extract_loss_kwargs(nn.SmoothL1Loss(beta=0.5))
        assert result["beta"] == 0.5

    def test_huber_loss(self):
        result = ArchitectureResolver.extract_loss_kwargs(nn.HuberLoss(delta=1.0))
        assert result["delta"] == 1.0

    def test_bce_with_logits(self):
        result = ArchitectureResolver.extract_loss_kwargs(nn.BCEWithLogitsLoss())
        assert "reduction" in result

    def test_cross_entropy(self):
        result = ArchitectureResolver.extract_loss_kwargs(nn.CrossEntropyLoss(label_smoothing=0.1))
        assert result["label_smoothing"] == 0.1

    def test_unsupported_raises(self):
        class CustomLoss(nn.Module):
            def forward(self, pred, target):
                return (pred - target).abs().mean()

        with pytest.raises(ValueError, match="does not yet support loss type"):
            ArchitectureResolver.extract_loss_kwargs(CustomLoss())

    def test_custom_loss_registration(self):
        class MyLoss(nn.Module):
            def __init__(self, temperature: float = 1.0):
                super().__init__()
                self.temperature = temperature

            def forward(self, pred, target):
                return ((pred - target) ** 2).mean()

        def my_extractor(m):
            return {"temperature": m.temperature}

        ArchitectureResolver.register_loss(MyLoss, my_extractor)
        result = ArchitectureResolver.extract_loss_kwargs(MyLoss(temperature=2.0))
        assert result == {"temperature": 2.0}

        del ArchitectureResolver._loss_extractors[MyLoss]


# ---------------------------------------------------------------------------
# Supported types introspection
# ---------------------------------------------------------------------------


class TestSupportedTypes:
    def test_model_types_nonempty(self):
        types = ArchitectureResolver.supported_model_types()
        assert len(types) >= 10
        assert nn.Linear in types

    def test_loss_types_nonempty(self):
        types = ArchitectureResolver.supported_loss_types()
        assert len(types) >= 5
        assert nn.MSELoss in types


# ---------------------------------------------------------------------------
# v0.3.0 extended type coverage
# ---------------------------------------------------------------------------


class TestExtendedModelTypes:
    """New layer types added in v0.3.0."""

    def test_elu(self):
        m = nn.ELU(alpha=0.5, inplace=True)
        result = ArchitectureResolver.extract_model_kwargs(m)
        assert result == {"alpha": 0.5, "inplace": True}

    def test_silu(self):
        m = nn.SiLU(inplace=False)
        result = ArchitectureResolver.extract_model_kwargs(m)
        assert result == {"inplace": False}

    def test_hardtanh(self):
        m = nn.Hardtanh(min_val=-2.0, max_val=2.0)
        result = ArchitectureResolver.extract_model_kwargs(m)
        assert result["min_val"] == -2.0
        assert result["max_val"] == 2.0

    def test_identity(self):
        result = ArchitectureResolver.extract_model_kwargs(nn.Identity())
        assert result == {}

    def test_conv1d(self):
        m = nn.Conv1d(3, 6, kernel_size=3, stride=2, bias=False)
        result = ArchitectureResolver.extract_model_kwargs(m)
        assert result["in_channels"] == 3
        assert result["out_channels"] == 6
        assert result["bias"] is False

    def test_conv3d(self):
        m = nn.Conv3d(2, 4, kernel_size=3)
        result = ArchitectureResolver.extract_model_kwargs(m)
        assert result["in_channels"] == 2
        assert result["out_channels"] == 4

    def test_batchnorm1d(self):
        m = nn.BatchNorm1d(16)
        result = ArchitectureResolver.extract_model_kwargs(m)
        assert result["num_features"] == 16

    def test_maxpool1d(self):
        m = nn.MaxPool1d(kernel_size=2)
        result = ArchitectureResolver.extract_model_kwargs(m)
        assert result["kernel_size"] == 2

    def test_adaptive_avg_pool2d(self):
        m = nn.AdaptiveAvgPool2d((1, 1))
        result = ArchitectureResolver.extract_model_kwargs(m)
        assert result["output_size"] == (1, 1)


class TestExtendedLossTypes:
    """New loss types added in v0.3.0."""

    def test_nll_loss(self):
        m = nn.NLLLoss(reduction="sum")
        result = ArchitectureResolver.extract_loss_kwargs(m)
        assert result["reduction"] == "sum"
        assert "ignore_index" in result

    def test_bce_loss(self):
        m = nn.BCELoss(reduction="mean")
        result = ArchitectureResolver.extract_loss_kwargs(m)
        assert result["reduction"] == "mean"

    def test_kldiv_loss(self):
        m = nn.KLDivLoss(reduction="batchmean", log_target=True)
        result = ArchitectureResolver.extract_loss_kwargs(m)
        assert result["reduction"] == "batchmean"
        assert result["log_target"] is True


class TestRebuildRoundTrip:
    """Verify new types round-trip through spec_runner builders."""

    def test_new_modules_have_builders(self):
        from wetrain.ops.spec_runner import MODULE_BUILDERS
        for name in [
            "ELU", "SiLU", "Hardtanh", "Identity", "Conv1d", "Conv3d",
            "BatchNorm1d", "MaxPool1d", "AdaptiveAvgPool2d",
        ]:
            assert name in MODULE_BUILDERS, f"{name} missing from MODULE_BUILDERS"

    def test_new_losses_have_builders(self):
        from wetrain.ops.spec_runner import LOSS_BUILDERS
        for name in ["BCELoss", "NLLLoss", "KLDivLoss"]:
            assert name in LOSS_BUILDERS, f"{name} missing from LOSS_BUILDERS"

    def test_extractor_builder_module_symmetry(self):
        """Every extractor type (except Sequential) must have a builder."""
        from torch import nn as _nn

        from wetrain.ops.spec_runner import MODULE_BUILDERS
        for module_type in ArchitectureResolver.supported_model_types():
            name = module_type.__name__
            if name == "Sequential":
                continue
            assert name in MODULE_BUILDERS, f"extractor {name} has no builder"

    def test_extractor_builder_loss_symmetry(self):
        """Every loss extractor type must have a builder."""
        from wetrain.ops.spec_runner import LOSS_BUILDERS
        for loss_type in ArchitectureResolver.supported_loss_types():
            name = loss_type.__name__
            assert name in LOSS_BUILDERS, f"loss extractor {name} has no builder"
