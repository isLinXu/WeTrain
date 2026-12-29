"""Unit tests for cross-modal adapters: HuggingFace Diffusers and LeRobot."""

from __future__ import annotations

from pathlib import Path

from wetrain import InterventionPolicy, KLDivergenceGuard
from wetrain.core.experiment import Experiment
from wetrain.governance import PreCommitGate, PreCommitGatePolicy
from wetrain.integrations import (
    build_diffusers_adapter,
    build_lerobot_adapter,
    normalize_diffusers_metrics,
    normalize_lerobot_metrics,
)


class _FakeOptimizer:
    def __init__(self, lr: float) -> None:
        self.param_groups = [{"lr": float(lr)}]


def test_diffusers_flow_matching_pre_commit_and_governed_lr(tmp_path: Path) -> None:
    opt = _FakeOptimizer(lr=1e-4)
    gate = PreCommitGate(PreCommitGatePolicy(max_grad_norm=5.0, grad_norm_metric="grad_norm"))
    gate.record_anchor(step=0, path="diffusers://lora-step-0")
    exp = (
        Experiment("flux-lora", artifact_dir=tmp_path / "diff", enable_checkpoints=False)
        .model("flux-dev-lora")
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
    adapter = build_diffusers_adapter(exp.bridge(), optimizer=opt, pre_commit_gate=gate)
    raw = {
        "flow_matching_loss": 0.48,
        "grad_norm": 19.5,
        "eval/fid": 14.2,
        "eval/clip_score": 0.34,
    }
    dec = adapter.evaluate_pre_commit(raw, step=1)
    assert dec.commit is False and dec.should_rollback is True
    assert dec.safe_anchor_path == "diffusers://lora-step-0"

    adapter.report_diffusers_step(raw, step=1)
    assert abs(opt.param_groups[0]["lr"] - 5e-5) < 1e-12
    adapter.finish()

    norm = normalize_diffusers_metrics(raw)
    assert norm["loss"] == 0.48 and norm["fid"] == 14.2 and norm["clip_score"] == 0.34


def test_lerobot_embodied_policy_periodic_sim_eval_and_governed_lr(tmp_path: Path) -> None:
    opt = _FakeOptimizer(lr=1e-4)
    gate = PreCommitGate(PreCommitGatePolicy(max_grad_norm=5.0, grad_norm_metric="grad_norm"))
    gate.record_anchor(step=0, path="lerobot://act-step-0")
    exp = (
        Experiment("lerobot-act", artifact_dir=tmp_path / "lr", enable_checkpoints=False)
        .model("act-aloha")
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
    adapter = build_lerobot_adapter(exp.bridge(), optimizer=opt, pre_commit_gate=gate)
    # Step 1: periodic simulation evaluation log
    adapter.report_lerobot_step(
        {"l1_loss": 0.21, "grad_norm": 0.8, "eval/pc_success": 72.0, "eval/avg_sum_reward": 0.78},
        step=1,
    )
    assert abs(opt.param_groups[0]["lr"] - 1e-4) < 1e-12
    # Step 2: train-only step without eval/pc_success -> metric_is_fresh must be False for eval_success_rate
    adapter.report_lerobot_step({"l1_loss": 0.19, "grad_norm": 15.0}, step=2)
    assert adapter.bridge.state.metric_is_fresh("eval_success_rate") is False
    assert abs(opt.param_groups[0]["lr"] - 5e-5) < 1e-12
    adapter.finish()

    norm = normalize_lerobot_metrics(
        {"l1_loss": 0.21, "eval/pc_success": 72.0, "eval/avg_sum_reward": 0.78}
    )
    assert norm["loss"] == 0.21 and norm["eval_success_rate"] == 72.0 and norm["reward"] == 0.78
