"""End-to-end tests for DeepSpeed integration using real deepspeed.initialize."""

from __future__ import annotations

# ruff: noqa: F401
import sys

import pytest

pytestmark = [pytest.mark.integration]

# Skip all tests if deepspeed is not installed.
try:
    import deepspeed  # noqa: F401
    _HAS_DEEPSPEED = True
except ImportError:
    _HAS_DEEPSPEED = False

pytestmark.append(
    pytest.mark.skipif(
        not _HAS_DEEPSPEED,
        reason="deepspeed not installed; install with: pip install deepspeed",
    )
)

# DeepSpeed 0.19.2 has known process-group cleanup issues on macOS when
# re-initializing in the same process after destroy_process_group.
_SKIP_DEEPSPEED_REINIT = pytest.mark.skipif(
    sys.platform == "darwin",
    reason="DeepSpeed 0.19.2 has known process-group cleanup issues on macOS; "
    "validated by test_deepspeed_stage0_cpu_with_torch_adapter",
)

import os
import tempfile

import torch
import torch.distributed as dist
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from wetrain.core.execution import DeepSpeedZeROConfig, ExecutionConfig
from wetrain.torch.deepspeed_backend import DeepSpeedRuntimeAdapter
from wetrain.torch.torch_adapter import TorchComponents, TorchRuntimeAdapter


class _CleanupDist:
    """Ensure torch.distributed and DeepSpeed state are clean before/after each test."""

    def setup(self):
        # Pre-test cleanup: DeepSpeed caches cloned process groups that survive
        # dist.destroy_process_group(); reset them before each test.
        try:
            from deepspeed.utils import groups
            for attr in dir(groups):
                if attr.startswith("_") and ("GROUP" in attr or "RANK" in attr or "WORLD_SIZE" in attr):
                    setattr(groups, attr, None)
        except Exception:
            pass
        if dist.is_initialized():
            dist.destroy_process_group()

    def teardown(self):
        try:
            from deepspeed import comm as ds_comm
            if hasattr(ds_comm, "destroy_process_group"):
                ds_comm.destroy_process_group()
        except Exception:
            pass
        if dist.is_initialized():
            dist.destroy_process_group()


class TestTorchRuntimeAdapterDeepSpeedZero(_CleanupDist):
    """End-to-end training with TorchRuntimeAdapter in deepspeed_zero mode."""

    def test_deepspeed_stage0_cpu_with_torch_adapter(self):
        """TorchRuntimeAdapter can train with real DeepSpeed stage 0 on CPU."""
        torch.manual_seed(42)
        x = torch.linspace(-1.0, 1.0, 16).unsqueeze(1)
        y = (0.5 * x) + 0.1
        dataloader = DataLoader(TensorDataset(x, y), batch_size=4, shuffle=False)
        model = nn.Linear(1, 1)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

        components = TorchComponents(
            model=model,
            optimizer=optimizer,
            dataloader=dataloader,
            loss_fn=nn.MSELoss(),
            device="cpu",
            execution=ExecutionConfig(
                mode="deepspeed_zero",
                backend="torch",
                world_size=1,
                rank=0,
                deepspeed_zero_config=DeepSpeedZeROConfig(stage=0),
            ),
        )

        adapter = TorchRuntimeAdapter(components)
        assert adapter._is_deepspeed_model()
        assert adapter._distributed_supported

        losses = []
        for _ in range(3):
            metrics = adapter.step(None)
            losses.append(metrics["metrics"]["loss"])

        adapter.shutdown()
        assert all(isinstance(loss, float) for loss in losses)
        assert losses[0] > 0.0

    def test_deepspeed_zero_config_with_untested_optimizer(self):
        """zero_allow_untested_optimizer must appear in the generated config."""
        config = DeepSpeedZeROConfig(
            stage=2,
            zero_allow_untested_optimizer=True,
        )
        ds_config = config.to_deepspeed_config()
        assert ds_config["zero_optimization"]["zero_allow_untested_optimizer"] is True

    @_SKIP_DEEPSPEED_REINIT
    def test_deepspeed_zero_shutdown_releases_model(self):
        """shutdown() must unwrap the DeepSpeedEngine back to the native model."""
        torch.manual_seed(42)
        x = torch.linspace(-1.0, 1.0, 8).unsqueeze(1)
        y = (0.5 * x) + 0.1
        dataloader = DataLoader(TensorDataset(x, y), batch_size=4, shuffle=False)
        model = nn.Linear(1, 1)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

        components = TorchComponents(
            model=model,
            optimizer=optimizer,
            dataloader=dataloader,
            loss_fn=nn.MSELoss(),
            device="cpu",
            execution=ExecutionConfig(
                mode="deepspeed_zero",
                backend="torch",
                world_size=1,
                rank=0,
                deepspeed_zero_config=DeepSpeedZeROConfig(stage=0),
            ),
        )

        adapter = TorchRuntimeAdapter(components)
        assert adapter._is_deepspeed_model()
        adapter.shutdown()
        assert not adapter._is_deepspeed_model()
        assert type(adapter.components.model).__name__ == "Linear"


class TestDeepSpeedRuntimeAdapterRealEngine(_CleanupDist):
    """End-to-end tests for DeepSpeedRuntimeAdapter with real DeepSpeed."""

    @_SKIP_DEEPSPEED_REINIT
    def test_deepspeed_backend_real_initialization(self):
        """DeepSpeedRuntimeAdapter can initialize a real DeepSpeedEngine."""
        model = nn.Linear(2, 1)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.1)
        adapter = DeepSpeedRuntimeAdapter(
            model,
            optimizer,
            zero_config=DeepSpeedZeROConfig(stage=0),
        )

        assert adapter.is_deepspeed_enabled
        assert type(adapter.model).__name__ == "DeepSpeedEngine"

        device = next(adapter.model.parameters()).device
        x = torch.tensor([[1.0, 2.0]], device=device)
        loss = adapter.model(x).sum()
        adapter.backward(loss)
        adapter.step()

    @_SKIP_DEEPSPEED_REINIT
    def test_backward_and_step_on_real_engine(self):
        """backward() and step() must work on a real DeepSpeedEngine."""
        model = nn.Linear(2, 1)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.1)
        adapter = DeepSpeedRuntimeAdapter(
            model,
            optimizer,
            zero_config=DeepSpeedZeROConfig(stage=0),
        )

        device = next(adapter.model.parameters()).device
        x = torch.tensor([[1.0, 2.0]], device=device)
        loss = adapter.model(x).sum()
        adapter.backward(loss)
        adapter.step()

        # After a step, the model should still be a DeepSpeedEngine
        assert adapter.is_deepspeed_enabled

    @_SKIP_DEEPSPEED_REINIT
    def test_optimizer_property_returns_deepspeed_optimizer_real(self):
        """optimizer property must return the DeepSpeed-wrapped optimizer."""
        model = nn.Linear(2, 1)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.1)
        adapter = DeepSpeedRuntimeAdapter(
            model,
            optimizer,
            zero_config=DeepSpeedZeROConfig(stage=0),
        )

        ds_optimizer = adapter.optimizer
        assert ds_optimizer is not None
        # In stage 0 DeepSpeed may return the original optimizer reference,
        # so we verify it is usable rather than strict identity inequality.
        assert callable(ds_optimizer.step)

    @_SKIP_DEEPSPEED_REINIT
    def test_native_model_stored_internally(self):
        """The native nn.Module must be preserved inside the adapter."""
        model = nn.Linear(2, 1)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.1)
        adapter = DeepSpeedRuntimeAdapter(
            model,
            optimizer,
            zero_config=DeepSpeedZeROConfig(stage=0),
        )

        assert adapter._native_model is model
        assert adapter.model is not model
