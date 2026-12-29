"""Unit tests for Megatron-LM, PyTorch TorchTitan, and DeepSpeedEngine thin adapters."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from wetrain import InterventionPolicy, KLDivergenceGuard
from wetrain.core.experiment import Experiment
from wetrain.governance import PreCommitGate, PreCommitGatePolicy
from wetrain.integrations import (
    build_deepspeed_adapter,
    build_megatron_adapter,
    build_torchtitan_adapter,
    normalize_deepspeed_metrics,
    normalize_megatron_metrics,
    normalize_torchtitan_metrics,
)


class _FakeOptimizer:
    def __init__(self, lr: float) -> None:
        self.param_groups = [{"lr": float(lr)}]


def test_megatron_adapter_grad_norm_pre_commit_and_governed_lr(tmp_path: Path) -> None:
    opt = _FakeOptimizer(lr=1.5e-4)
    gate = PreCommitGate(PreCommitGatePolicy(max_grad_norm=5.0, grad_norm_metric="grad_norm"))
    gate.record_anchor(step=0, path="megatron://iter-0")
    exp = (
        Experiment("megatron-pretrain", artifact_dir=tmp_path / "meg", enable_checkpoints=False)
        .model("gpt-7b")
        .optimizer("adamw", learning_rate=1.5e-4)
        .goal(primary_metric="loss", direction="min", target=0.0, max_steps=10)
        .interventions(
            InterventionPolicy.learning_rate(
                max_calls=2,
                cooldown_steps=0,
                min_lr=3e-5,
                max_lr=2e-4,
            )
        )
        .agent(
            KLDivergenceGuard(
                max_kl=5.0,
                metric="grad_norm",
                reduce_factor=0.5,
                min_lr=3e-5,
                cooldown_steps=0,
            )
        )
    )
    adapter = build_megatron_adapter(exp.bridge(), optimizer=opt, pre_commit_gate=gate)
    raw = {
        "lm loss": 2.35,
        "grad-norm": 18.4,
        "learning-rate": 1.5e-4,
        "loss-scale": 1024.0,
        "skipped-iter": 0,
        "throughput per GPU (TFLOP/s/GPU)": 142.5,
    }
    dec = adapter.evaluate_pre_commit(raw, step=1)
    assert dec.commit is False and dec.should_rollback is True
    assert dec.safe_anchor_path == "megatron://iter-0"

    adapter.report_megatron_iteration(raw, iteration=1)
    assert abs(opt.param_groups[0]["lr"] - 7.5e-5) < 1e-12
    adapter.finish()

    norm = normalize_megatron_metrics(raw)
    assert norm["loss"] == 2.35 and norm["grad_norm"] == 18.4 and norm["tflops_per_gpu"] == 142.5


def test_torchtitan_optimizers_container_sync_and_pre_commit(tmp_path: Path) -> None:
    opt_a = _FakeOptimizer(lr=3e-4)
    opt_b = _FakeOptimizer(lr=3e-4)
    container = SimpleNamespace(optimizers=[opt_a, opt_b])
    gate = PreCommitGate(PreCommitGatePolicy(max_grad_norm=4.0, grad_norm_metric="grad_norm"))

    exp = (
        Experiment("torchtitan-fsdp2", artifact_dir=tmp_path / "titan", enable_checkpoints=False)
        .model("llama3-8b")
        .optimizer("adamw", learning_rate=3e-4)
        .goal(primary_metric="loss", direction="min", target=0.0, max_steps=10)
        .interventions(
            InterventionPolicy.learning_rate(
                max_calls=2,
                cooldown_steps=0,
                min_lr=5e-5,
                max_lr=5e-4,
            )
        )
        .agent(
            KLDivergenceGuard(
                max_kl=4.0,
                metric="grad_norm",
                reduce_factor=0.5,
                min_lr=5e-5,
                cooldown_steps=0,
            )
        )
    )
    adapter = build_torchtitan_adapter(
        exp.bridge(),
        optimizers_container=container,
        pre_commit_gate=gate,
    )
    raw = {
        "loss_metrics/global_avg_loss": 2.15,
        "grad_norm": 12.0,
        "throughput/mfu": 0.46,
        "memory/max_active(GiB)": 54.2,
    }
    assert adapter.evaluate_pre_commit(raw, step=1).commit is False
    adapter.report_torchtitan_step(raw, step=1)
    # Both sub-optimizers in TorchTitan's OptimizersContainer must be synchronized!
    assert abs(opt_a.param_groups[0]["lr"] - 1.5e-4) < 1e-12
    assert abs(opt_b.param_groups[0]["lr"] - 1.5e-4) < 1e-12
    adapter.finish()

    norm = normalize_torchtitan_metrics(raw)
    assert norm["loss"] == 2.15 and norm["mfu"] == 0.46 and norm["max_mem_gib"] == 54.2


def test_deepspeed_engine_auto_optimizer_binding_and_governed_lr(tmp_path: Path) -> None:
    ds_opt = _FakeOptimizer(lr=1e-4)
    fake_engine = SimpleNamespace(optimizer=ds_opt)
    gate = PreCommitGate(PreCommitGatePolicy(max_grad_norm=5.0, grad_norm_metric="grad_norm"))

    exp = (
        Experiment("deepspeed-zero", artifact_dir=tmp_path / "ds", enable_checkpoints=False)
        .model("llm-7b")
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
    adapter = build_deepspeed_adapter(exp.bridge(), engine=fake_engine, pre_commit_gate=gate)
    raw = {"train_loss": 1.95, "global_grad_norm": 9.5, "overflow": 0, "samples_per_sec": 64.0}
    assert adapter.evaluate_pre_commit(raw, step=1).commit is False
    adapter.report_deepspeed_step(raw, step=1)
    assert abs(ds_opt.param_groups[0]["lr"] - 5e-5) < 1e-12
    assert adapter.current_lr is not None and abs(adapter.current_lr - 5e-5) < 1e-12
    adapter.finish()

    norm = normalize_deepspeed_metrics(raw)
    assert norm["loss"] == 1.95 and norm["grad_norm"] == 9.5 and norm["throughput_sps"] == 64.0
