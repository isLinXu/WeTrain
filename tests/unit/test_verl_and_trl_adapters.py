"""Unit tests for ByteDance verl and HuggingFace TRL thin control-plane adapters."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from wetrain import InterventionPolicy, KLDivergenceGuard
from wetrain.agents import CollapseMonitorConfig, CollapseSpectralMonitor
from wetrain.core.experiment import Experiment
from wetrain.governance import PreCommitGate, PreCommitGatePolicy
from wetrain.integrations import (
    build_trl_callback,
    build_verl_adapter,
    normalize_trl_metrics,
    normalize_verl_metrics,
)


class _FakeOptimizer:
    def __init__(self, lr: float) -> None:
        self.param_groups = [{"lr": float(lr)}]


def test_verl_adapter_observe_only_and_governed_kl_with_collapse_and_pre_commit(tmp_path: Path) -> None:
    # 1. Observe-only parity: apply_learning_rate=False never mutates LR.
    cfg_lr = {"lr": 1e-5}
    exp_obs = (
        Experiment("verl-obs", artifact_dir=tmp_path / "obs", enable_checkpoints=False)
        .model("qwen35-4b")
        .optimizer("adamw", learning_rate=1e-5)
        .goal(primary_metric="reward", direction="max", target=1.0, max_steps=10)
    )
    ad_obs = build_verl_adapter(
        exp_obs.bridge(),
        lr_getter=lambda: cfg_lr["lr"],
        lr_setter=lambda v: cfg_lr.__setitem__("lr", v),
        apply_learning_rate=False,
    )
    ad_obs.report_verl_step(
        {"actor/pg_loss": -0.02, "actor/kl_loss": 0.05, "critic/score/mean": 0.65},
        step=1,
    )
    assert cfg_lr["lr"] == 1e-5
    assert ad_obs.should_stop is False
    ad_obs.finish()

    # 2. Governed KL guard + PreCommitGate + CollapseSpectralMonitor on RayPPO/GRPO metrics.
    opt = _FakeOptimizer(lr=1e-4)
    gate = PreCommitGate(PreCommitGatePolicy(max_kl=0.10, kl_metric="kl"))
    gate.record_anchor(step=0, path="verl://ckpt-step-0")
    collapse = CollapseSpectralMonitor(CollapseMonitorConfig(min_entropy=0.20))

    exp_gov = (
        Experiment("verl-gov", artifact_dir=tmp_path / "gov", enable_checkpoints=False)
        .model("qwen35-4b")
        .optimizer("adamw", learning_rate=1e-4)
        .goal(primary_metric="reward", direction="max", target=1.0, max_steps=10)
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
                max_kl=0.10,
                metric="kl",
                reduce_factor=0.5,
                min_lr=2.5e-5,
                cooldown_steps=0,
            )
        )
    )
    ad_gov = build_verl_adapter(
        exp_gov.bridge(),
        optimizer=opt,
        pre_commit_gate=gate,
        collapse_monitor=collapse,
    )
    spike_metrics = {
        "actor/pg_loss": 0.85,
        "actor/kl_loss": 0.45,
        "actor/entropy": 0.08,
        "critic/score/mean": 0.40,
        "response_length/mean": 512.0,
    }
    dec = ad_gov.evaluate_pre_commit(spike_metrics, step=1)
    assert dec.commit is False and dec.should_rollback is True
    assert dec.safe_anchor_path == "verl://ckpt-step-0"

    ad_gov.report_verl_step(
        spike_metrics,
        step=1,
        rollout_texts=["Looping thought endlessly. " * 25],
    )
    assert abs(opt.param_groups[0]["lr"] - 5e-5) < 1e-12
    assert ad_gov.last_collapse_report is not None
    assert ad_gov.last_collapse_report.severity == "critical"
    ad_gov.finish()

    norm = normalize_verl_metrics(spike_metrics)
    assert norm["kl"] == 0.45 and norm["reward"] == 0.40 and norm["loss"] == 0.85


def test_trl_callback_governed_grpo_dpo_lr_and_stop_signal(tmp_path: Path) -> None:
    opt = _FakeOptimizer(lr=2e-4)
    gate = PreCommitGate(PreCommitGatePolicy(max_kl=0.15, kl_metric="kl"))
    exp = (
        Experiment("trl-dpo", artifact_dir=tmp_path / "trl", enable_checkpoints=False)
        .model("qwen35-4b")
        .optimizer("adamw", learning_rate=2e-4)
        .goal(primary_metric="reward", direction="max", target=1.0, max_steps=10)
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
                max_kl=0.15,
                metric="kl",
                reduce_factor=0.5,
                min_lr=5e-5,
                cooldown_steps=0,
            )
        )
    )
    cb = build_trl_callback(exp.bridge(), optimizer=opt, pre_commit_gate=gate)
    state = SimpleNamespace(global_step=1)
    control = SimpleNamespace(should_training_stop=False)
    logs = {
        "loss": 0.65,
        "kl": 0.35,
        "rewards/margins": 0.12,
        "rewards/accuracies": 0.85,
        "completion_length": 240.0,
    }
    cb.on_log(None, state, control, logs=logs)
    assert abs(opt.param_groups[0]["lr"] - 1e-4) < 1e-12
    assert cb.last_pre_commit is not None and cb.last_pre_commit.commit is False

    cb.on_train_end(None, state, control)
    norm = normalize_trl_metrics(logs)
    assert norm["dpo/margin"] == 0.12 and norm["dpo/accuracy"] == 0.85 and norm["kl"] == 0.35
