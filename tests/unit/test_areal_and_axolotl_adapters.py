"""Unit tests for Ant Group AReaL async RL and Axolotl thin control-plane adapters."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from wetrain import InterventionPolicy, KLDivergenceGuard
from wetrain.agents.collapse_monitor import CollapseSpectralMonitor
from wetrain.core.experiment import Experiment
from wetrain.governance import (
    PreCommitGate,
    PreCommitGatePolicy,
    certify_areal_control_plane,
    certify_axolotl_control_plane,
)
from wetrain.integrations import (
    build_areal_adapter,
    build_axolotl_callback,
    normalize_areal_metrics,
    normalize_axolotl_metrics,
)


class _DummyOptimizer:
    def __init__(self, lr: float = 2e-4) -> None:
        self.param_groups = [{"lr": float(lr)}]


def test_areal_adapter_staleness_collapse_pre_commit_and_lr_governance(tmp_path: Path) -> None:
    norm = normalize_areal_metrics(
        {
            "actor/loss": 0.42,
            "actor/kl": 0.08,
            "actor/entropy": 0.95,
            "rollout/reward_mean": 0.65,
            "staleness/mean": 2.5,
        }
    )
    assert norm["loss"] == 0.42
    assert norm["kl"] == 0.08
    assert norm["entropy"] == 0.95
    assert norm["reward"] == 0.65
    assert norm["policy_staleness"] == 2.5

    gate = PreCommitGate(PreCommitGatePolicy(max_kl=0.10, kl_metric="kl"))
    gate.record_anchor(step=0, path="areal://anchor-0")
    collapse = CollapseSpectralMonitor()

    exp = (
        Experiment("areal-test", artifact_dir=tmp_path, enable_checkpoints=False)
        .model("sim-areal-actor")
        .optimizer("adamw", learning_rate=2e-4)
        .goal(primary_metric="reward", direction="max", target=1.0, max_steps=10)
        .interventions(InterventionPolicy.learning_rate(max_calls=2, cooldown_steps=0, min_lr=5e-5, max_lr=2e-4))
        .agent(KLDivergenceGuard(max_kl=0.10, metric="kl", reduce_factor=0.5, min_lr=5e-5, cooldown_steps=0))
    )
    opt = _DummyOptimizer(lr=2e-4)
    adapter = build_areal_adapter(
        exp.bridge(),
        optimizer=opt,
        pre_commit_gate=gate,
        collapse_monitor=collapse,
    )

    # Step 1: healthy async actor step
    adapter.report_areal_step(
        {"actor/loss": 0.45, "actor/kl": 0.02, "actor/entropy": 1.0, "rollout/reward_mean": 0.55, "staleness/mean": 1.1},
        step=1,
    )
    assert opt.param_groups[0]["lr"] == 2e-4

    # Step 2: stale off-policy KL spike -> PreCommitGate rejects & governed LR halves
    dec = adapter.evaluate_pre_commit({"actor/loss": 2.4, "actor/kl": 0.85, "staleness/mean": 9.0}, step=2)
    assert dec is not None
    assert not dec.commit and dec.should_rollback and dec.safe_anchor_path == "areal://anchor-0"
    adapter.report_areal_step(
        {"actor/loss": 2.4, "actor/kl": 0.85, "actor/entropy": 0.2, "rollout/reward_mean": 0.15, "staleness/mean": 9.0},
        step=2,
    )
    assert abs(opt.param_groups[0]["lr"] - 1e-4) < 1e-12
    assert adapter.last_collapse_report is not None
    adapter.finish()


def test_axolotl_callback_on_log_pre_commit_and_lr_sync(tmp_path: Path) -> None:
    norm = normalize_axolotl_metrics({"loss": 0.6, "kl": 0.03, "rewards/margins": 0.12})
    assert norm["loss"] == 0.6 and norm["kl"] == 0.03

    gate = PreCommitGate(PreCommitGatePolicy(max_kl=0.10, kl_metric="kl"))
    gate.record_anchor(step=0, path="axolotl://anchor-0")

    exp = (
        Experiment("axolotl-test", artifact_dir=tmp_path, enable_checkpoints=False)
        .model("sim-axolotl-llm")
        .optimizer("adamw", learning_rate=2e-4)
        .goal(primary_metric="reward", direction="max", target=1.0, max_steps=10)
        .interventions(InterventionPolicy.learning_rate(max_calls=2, cooldown_steps=0, min_lr=5e-5, max_lr=2e-4))
        .agent(KLDivergenceGuard(max_kl=0.10, metric="kl", reduce_factor=0.5, min_lr=5e-5, cooldown_steps=0))
    )
    opt = _DummyOptimizer(lr=2e-4)
    cb = build_axolotl_callback(exp.bridge(), optimizer=opt, pre_commit_gate=gate)

    state = SimpleNamespace(global_step=1)
    control = SimpleNamespace(should_training_stop=False)
    cb.on_log(None, state, control, logs={"loss": 0.55, "kl": 0.02, "reward": 0.52})
    assert opt.param_groups[0]["lr"] == 2e-4
    assert cb.last_pre_commit is not None and cb.last_pre_commit.commit

    state2 = SimpleNamespace(global_step=2)
    cb.on_log(None, state2, control, logs={"loss": 2.8, "kl": 0.90, "reward": 0.15})
    assert cb.last_pre_commit is not None and (not cb.last_pre_commit.commit)
    assert cb.last_pre_commit.safe_anchor_path == "axolotl://anchor-0"
    assert abs(opt.param_groups[0]["lr"] - 1e-4) < 1e-12
    cb.on_train_end(None, state2, control)


def test_areal_and_axolotl_certify_l4() -> None:
    rep_areal = certify_areal_control_plane()
    rep_axolotl = certify_axolotl_control_plane()
    assert rep_areal.passed and rep_areal.achieved_level == "L4"
    assert rep_axolotl.passed and rep_axolotl.achieved_level == "L4"
