"""Unit tests for OpenRLHF and PyTorch torchtune thin control-plane adapters."""

from __future__ import annotations

from pathlib import Path

from wetrain import InterventionPolicy, KLDivergenceGuard
from wetrain.agents import CollapseMonitorConfig, CollapseSpectralMonitor
from wetrain.core.experiment import Experiment
from wetrain.governance import PreCommitGate, PreCommitGatePolicy
from wetrain.integrations import (
    build_openrlhf_adapter,
    build_torchtune_adapter,
    normalize_openrlhf_metrics,
    normalize_torchtune_metrics,
)


class _FakeOptimizer:
    def __init__(self, lr: float) -> None:
        self.param_groups = [{"lr": float(lr)}]


def test_openrlhf_adapter_governed_kl_pre_commit_and_collapse(tmp_path: Path) -> None:
    opt = _FakeOptimizer(lr=1e-5)
    gate = PreCommitGate(PreCommitGatePolicy(max_kl=0.10, kl_metric="kl"))
    gate.record_anchor(step=0, path="openrlhf://ckpt-0")
    monitor = CollapseSpectralMonitor(CollapseMonitorConfig(min_entropy=0.20))

    exp = (
        Experiment("openrlhf-grpo", artifact_dir=tmp_path / "openrlhf", enable_checkpoints=False)
        .model("qwen35-4b")
        .optimizer("adamw", learning_rate=1e-5)
        .goal(primary_metric="reward", direction="max", target=1.0, max_steps=10)
        .interventions(
            InterventionPolicy.learning_rate(
                max_calls=2,
                cooldown_steps=0,
                min_lr=2.5e-6,
                max_lr=2e-5,
            )
        )
        .agent(
            KLDivergenceGuard(
                max_kl=0.10,
                metric="kl",
                reduce_factor=0.5,
                min_lr=2.5e-6,
                cooldown_steps=0,
            )
        )
    )
    adapter = build_openrlhf_adapter(
        exp.bridge(),
        optimizer=opt,
        pre_commit_gate=gate,
        collapse_monitor=monitor,
    )
    raw = {
        "policy_loss": 0.42,
        "kl_mean": 0.35,
        "return": 0.55,
        "entropy_loss": 0.05,
        "response_length": 410.0,
    }
    dec = adapter.evaluate_pre_commit(raw, step=1)
    assert dec.commit is False and dec.should_rollback is True
    assert dec.safe_anchor_path == "openrlhf://ckpt-0"

    adapter.report_openrlhf_step(raw, step=1, rollout_texts=["Repeated loop step. " * 25])
    assert abs(opt.param_groups[0]["lr"] - 5e-6) < 1e-12
    assert adapter.last_collapse_report is not None
    assert adapter.last_collapse_report.severity == "critical"
    adapter.finish()

    norm = normalize_openrlhf_metrics(raw)
    assert norm["kl"] == 0.35 and norm["reward"] == 0.55 and norm["loss"] == 0.42


def test_torchtune_adapter_observe_only_and_governed_dpo_lr(tmp_path: Path) -> None:
    opt = _FakeOptimizer(lr=2e-4)
    gate = PreCommitGate(PreCommitGatePolicy(max_kl=0.12, kl_metric="kl"))
    exp = (
        Experiment("torchtune-dpo", artifact_dir=tmp_path / "tt", enable_checkpoints=False)
        .model("llama3-8b-lora")
        .optimizer("adamw", learning_rate=2e-4)
        .goal(primary_metric="dpo/margin", direction="max", target=5.0, max_steps=10)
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
                max_kl=0.12,
                metric="kl",
                reduce_factor=0.5,
                min_lr=5e-5,
                cooldown_steps=0,
            )
        )
    )
    adapter = build_torchtune_adapter(exp.bridge(), optimizer=opt, pre_commit_gate=gate)
    raw = {
        "loss": 0.58,
        "kl_loss": 0.28,
        "rewards/margins": 0.19,
        "rewards/accuracies": 0.90,
        "tokens_per_second_per_gpu": 3200.0,
    }
    assert adapter.evaluate_pre_commit(raw, step=1).commit is False
    adapter.report_recipe_step(raw, step=1)
    assert abs(opt.param_groups[0]["lr"] - 1e-4) < 1e-12
    assert adapter.current_lr is not None and abs(adapter.current_lr - 1e-4) < 1e-12
    adapter.finish()

    norm = normalize_torchtune_metrics(raw)
    assert norm["kl"] == 0.28 and norm["dpo/margin"] == 0.19 and norm["throughput_tps"] == 3200.0
