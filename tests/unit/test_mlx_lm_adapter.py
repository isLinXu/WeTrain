"""Unit & real Apple Silicon MLX tests for MLXLMControlAdapter."""

from __future__ import annotations

from pathlib import Path

import pytest

from wetrain import InterventionPolicy, KLDivergenceGuard
from wetrain.core.experiment import Experiment
from wetrain.governance import PreCommitGate, PreCommitGatePolicy
from wetrain.integrations import (
    build_mlx_lm_adapter,
    mlx_optimizer_lr_binding,
    normalize_mlx_metrics,
)


class _DuckMLXOptimizer:
    def __init__(self, lr: float) -> None:
        self.learning_rate = float(lr)
        self.step = 0


def test_mlx_lm_adapter_callback_and_governed_lr_zero_dep(tmp_path: Path) -> None:
    opt = _DuckMLXOptimizer(lr=1e-4)
    binding = mlx_optimizer_lr_binding(opt)
    assert abs(binding.read() - 1e-4) < 1e-12

    gate = PreCommitGate(PreCommitGatePolicy(max_grad_norm=5.0, grad_norm_metric="grad_norm"))
    gate.record_anchor(step=0, path="mlx://ckpt-0")
    exp = (
        Experiment("mlx-sim", artifact_dir=tmp_path / "sim", enable_checkpoints=False)
        .model("qwen-4b-4bit-lora")
        .optimizer("adamw", learning_rate=1e-4)
        .goal(primary_metric="loss", direction="min", target=0.0, max_steps=10)
        .interventions(
            InterventionPolicy.learning_rate(
                max_calls=2,
                cooldown_steps=0,
                min_lr=2.5e-5,
                max_lr=2e-4,
            )
        )
        .agent(
            KLDivergenceGuard(
                max_kl=5.0,
                metric="grad_norm",
                reduce_factor=0.5,
                min_lr=2.5e-5,
                cooldown_steps=0,
            )
        )
    )
    adapter = build_mlx_lm_adapter(exp.bridge(), optimizer=opt, pre_commit_gate=gate)
    spike_info = {"iteration": 1, "train_loss": 2.4, "grad_norm": 16.0, "tokens_per_sec": 850.0}
    dec = adapter.evaluate_pre_commit(spike_info, step=1)
    assert dec.commit is False and dec.should_rollback is True
    assert dec.safe_anchor_path == "mlx://ckpt-0"

    # Exercise native mlx-lm TrainingCallback protocol hooks.
    adapter.on_train_loss_report(spike_info)
    assert abs(opt.learning_rate - 5e-5) < 1e-12
    adapter.on_val_loss_report({"iteration": 1, "val_loss": 2.2})
    adapter.finish()

    norm = normalize_mlx_metrics(spike_info)
    assert norm["loss"] == 2.4 and norm["grad_norm"] == 16.0 and norm["throughput_tps"] == 850.0


def test_real_mlx_adamw_metal_gpu_lr_writeback(tmp_path: Path) -> None:
    mlx_core = pytest.importorskip("mlx.core")
    mlx_optim = pytest.importorskip("mlx.optimizers")

    opt = mlx_optim.AdamW(learning_rate=2e-4)
    exp = (
        Experiment("mlx-real-opt", artifact_dir=tmp_path / "real", enable_checkpoints=False)
        .model("mlx-metal")
        .optimizer("adamw", learning_rate=2e-4)
        .goal(primary_metric="loss", direction="min", target=0.0, max_steps=10)
        .interventions(
            InterventionPolicy.learning_rate(
                max_calls=2,
                cooldown_steps=0,
                min_lr=5e-5,
                max_lr=2e-4,
            )
        )
        .agent(
            KLDivergenceGuard(
                max_kl=5.0,
                metric="grad_norm",
                reduce_factor=0.5,
                min_lr=5e-5,
                cooldown_steps=0,
            )
        )
    )
    adapter = build_mlx_lm_adapter(exp.bridge(), optimizer=opt)
    # Feed real mx.array scalars to verify coercion + native mlx.optimizers.AdamW LR write-back.
    adapter.report_mlx_step(
        {"train_loss": mlx_core.array(1.9), "grad_norm": mlx_core.array(12.5)},
        step=1,
    )
    assert abs(float(opt.learning_rate.item()) - 1e-4) < 1e-7
    adapter.finish()
