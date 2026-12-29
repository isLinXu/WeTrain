"""Tests for enhanced ExecutionConfig: FSDP, gradient checkpointing, NCCL."""

from __future__ import annotations

import pytest

pytest.importorskip("torch")

import pytest
import torch

from wetrain.core.execution import ExecutionConfig, FSDPConfig, GradientCheckpointingConfig


class TestExecutionConfigDefaults:
    def test_default_values(self):
        cfg = ExecutionConfig()
        assert cfg.mode == "single"
        assert cfg.ddp_backend == "gloo"
        assert cfg.fsdp_config is None
        assert cfg.gradient_checkpointing is None

    def test_distributed_requested_ddp(self):
        cfg = ExecutionConfig(mode="ddp", world_size=2)
        assert cfg.distributed_requested() is True

    def test_distributed_requested_fsdp(self):
        cfg = ExecutionConfig(mode="fsdp", world_size=4)
        assert cfg.distributed_requested() is True

    def test_distributed_requested_single(self):
        cfg = ExecutionConfig(mode="single")
        assert cfg.distributed_requested() is False


class TestEffectiveBackend:
    def test_single_mode_returns_ddp_backend(self):
        cfg = ExecutionConfig(mode="single", ddp_backend="nccl")
        assert cfg.effective_backend() == "nccl"

    def test_ddp_mode_returns_ddp_backend(self):
        cfg = ExecutionConfig(mode="ddp", ddp_backend="gloo")
        assert cfg.effective_backend() == "gloo"

    def test_fsdp_mode_prefers_nccl(self):
        cfg = ExecutionConfig(mode="fsdp")
        # May return nccl or gloo depending on availability
        backend = cfg.effective_backend()
        assert backend in {"nccl", "gloo"}


class TestFSDPConfig:
    def test_default_values(self):
        cfg = FSDPConfig()
        assert cfg.shard_strategy == "full"
        assert cfg.wrap_min_num_params == 0
        assert cfg.use_orig_params is True
        assert cfg.mixed_precision is None

    def test_to_dict(self):
        cfg = FSDPConfig(shard_strategy="shard_grad_op", mixed_precision="bf16")
        d = cfg.to_dict()
        assert d["shard_strategy"] == "shard_grad_op"
        assert d["mixed_precision"] == "bf16"

    def test_custom_values(self):
        cfg = FSDPConfig(shard_strategy="no_shard", wrap_min_num_params=1_000_000)
        assert cfg.shard_strategy == "no_shard"
        assert cfg.wrap_min_num_params == 1_000_000


class TestGradientCheckpointingConfig:
    def test_default_values(self):
        cfg = GradientCheckpointingConfig()
        assert cfg.enabled is False
        assert cfg.checkpoint_layers is None
        assert cfg.use_rng is True

    def test_to_dict(self):
        cfg = GradientCheckpointingConfig(enabled=True, checkpoint_layers={"layer.0", "layer.1"})
        d = cfg.to_dict()
        assert d["enabled"] is True
        assert d["checkpoint_layers"] == ["layer.0", "layer.1"]

    def test_to_dict_no_layers(self):
        cfg = GradientCheckpointingConfig(enabled=True)
        d = cfg.to_dict()
        assert d["checkpoint_layers"] is None


class TestExecutionConfigWithFSDP:
    def test_fsdp_config_attached(self):
        fsdp = FSDPConfig(shard_strategy="shard_grad_op")
        cfg = ExecutionConfig(mode="fsdp", world_size=4, fsdp_config=fsdp)
        assert cfg.fsdp_config is not None
        assert cfg.fsdp_config.shard_strategy == "shard_grad_op"

    def test_gc_config_attached(self):
        gc = GradientCheckpointingConfig(enabled=True)
        cfg = ExecutionConfig(mode="ddp", world_size=2, gradient_checkpointing=gc)
        assert cfg.gradient_checkpointing is not None
        assert cfg.gradient_checkpointing.enabled is True


class TestTorchBackendGradientCheckpointingSafety:
    """Test that gradient checkpointing skips stateful modules."""

    def test_is_stateful_module_batchnorm(self):
        from torch import nn

        from wetrain.torch.torch_backend import TorchRuntimeAdapter

        bn = nn.BatchNorm2d(32)
        assert TorchRuntimeAdapter._is_stateful_module(bn) is True

    def test_is_stateful_module_linear(self):
        from torch import nn

        from wetrain.torch.torch_backend import TorchRuntimeAdapter

        linear = nn.Linear(4, 4)
        assert TorchRuntimeAdapter._is_stateful_module(linear) is False

    def test_is_stateful_module_aux_loss_provider(self):
        from torch import nn

        from wetrain.torch.auxiliary_losses import AuxiliaryLossProvider
        from wetrain.torch.torch_backend import TorchRuntimeAdapter

        class AuxModule(nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = nn.Linear(4, 4)

            def forward(self, x):
                return self.linear(x)

            def auxiliary_losses(self):
                return {"test": torch.tensor(0.1)}

        m = AuxModule()
        assert TorchRuntimeAdapter._is_stateful_module(m) is True

    def test_eligible_checkpoint_modules_excludes_bn(self):
        from torch import nn

        from wetrain.torch.torch_backend import TorchRuntimeAdapter

        model = nn.Sequential(
            nn.Linear(4, 8),
            nn.BatchNorm2d(8),
            nn.ReLU(),
        )
        eligible = TorchRuntimeAdapter._eligible_checkpoint_modules(model)
        # BatchNorm should be excluded; Linear should be included
        eligible_types = [type(m) for m in eligible]
        assert nn.BatchNorm2d not in eligible_types
        assert nn.Linear in eligible_types

    def test_eligible_checkpoint_modules_with_allowlist(self):
        from torch import nn

        from wetrain.torch.torch_backend import TorchRuntimeAdapter

        model = nn.Sequential(
            nn.Linear(4, 8),
            nn.Linear(8, 4),
        )
        eligible = TorchRuntimeAdapter._eligible_checkpoint_modules(
            model, checkpoint_layers={"0"}
        )
        # Only the first Linear (named "0") should be eligible
        assert len(eligible) == 1
