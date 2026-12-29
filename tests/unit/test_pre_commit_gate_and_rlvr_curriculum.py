"""Unit tests for PreCommitGate (Ping-Pong anchors) and RLVRCurriculumController."""

from __future__ import annotations

import random
from pathlib import Path

import pytest

from wetrain import Experiment, InterventionPolicy, KLDivergenceGuard
from wetrain.governance.pre_commit_gate import PreCommitGate, PreCommitGatePolicy
from wetrain.integrations import build_pytrio_adapter
from wetrain.orchestration.rlvr_curriculum import RLVRCurriculumController


def test_pre_commit_gate_ping_pong_anchors_and_spike_rejection() -> None:
    gate = PreCommitGate(
        PreCommitGatePolicy(
            max_kl=0.10,
            max_grad_norm=5.0,
            max_loss_ratio=3.0,
            anchor_interval_steps=2,
            rollback_after_consecutive_rejects=1,
        )
    )

    # Step 1: healthy -> commit & save initial anchor into slot_0
    d1 = gate.evaluate(step=1, metrics={"loss": 0.70, "dpo/kl_penalty": 0.01, "grad_norm": 1.0})
    assert d1.commit is True
    assert d1.should_rollback is False
    assert d1.should_save_anchor is True
    assert gate.record_anchor(step=1, path="trio://ckpt/step-1") == "slot_0"
    assert gate.active_anchor == (1, "trio://ckpt/step-1")

    # Step 2: healthy -> commit & rotate Ping-Pong anchor into slot_1 (streak == 2)
    d2 = gate.evaluate(step=2, metrics={"loss": 0.68, "dpo/kl_penalty": 0.03, "grad_norm": 1.2})
    assert d2.commit is True
    assert d2.should_save_anchor is True
    assert gate.record_anchor(step=2, path="trio://ckpt/step-2") == "slot_1"
    assert gate.active_anchor == (2, "trio://ckpt/step-2")
    assert gate.previous_anchor == (1, "trio://ckpt/step-1")

    # Step 3: KL explosion + loss spike -> reject commit & signal rollback to slot_1
    d3 = gate.evaluate(step=3, metrics={"loss": 12.5, "dpo/kl_penalty": 45.0, "grad_norm": 1.5})
    assert d3.commit is False
    assert d3.should_rollback is True
    assert d3.safe_anchor_path == "trio://ckpt/step-2"
    assert d3.safe_anchor_step == 2
    assert any(t.startswith("kl_exceeded:") for t in d3.triggers)
    assert any(t.startswith("loss_spike:") for t in d3.triggers)

    # Step 4: NaN metric -> rejected
    d4 = gate.evaluate(step=4, metrics={"loss": float("nan"), "dpo/kl_penalty": 0.02})
    assert d4.commit is False
    assert "non_finite:loss" in d4.triggers

    stats = gate.stats()
    assert stats["committed_steps"] == 2
    assert stats["rejected_steps"] == 2
    assert stats["rollbacks_triggered"] == 2
    assert stats["anchors_saved"] == 2


def test_pytrio_adapter_pre_commit_gate_integration(tmp_path: Path) -> None:
    gate = PreCommitGate(PreCommitGatePolicy(max_kl=0.10, anchor_interval_steps=1))
    gate.record_anchor(step=0, path="trio://ckpt/init")
    exp = (
        Experiment("pytrio-precommit", artifact_dir=tmp_path, enable_checkpoints=False)
        .model("qwen-lora")
        .optimizer("adamw", learning_rate=2e-4)
        .goal(primary_metric="dpo/loss", direction="min", target=0.0, max_steps=5)
        .interventions(InterventionPolicy.learning_rate(max_calls=5, cooldown_steps=0, min_lr=1e-5, max_lr=1e-3))
        .agent(KLDivergenceGuard(max_kl=0.10, metric="dpo/kl_penalty", reduce_factor=0.5, min_lr=1e-5, cooldown_steps=0))
    )
    adapter = build_pytrio_adapter(exp.bridge(), learning_rate=2e-4, pre_commit_gate=gate)

    dec = adapter.evaluate_pre_commit({"metrics": {"dpo/loss": 5.0, "dpo/kl_penalty": 10.0}}, step=1)
    assert dec.commit is False
    assert dec.should_rollback is True
    assert dec.safe_anchor_path == "trio://ckpt/init"

    adapter.report_pytrio_step({"metrics": {"dpo/loss": 5.0, "dpo/kl_penalty": 10.0}}, step=1)
    assert adapter.current_adam_params().learning_rate == pytest.approx(1e-4)
    assert adapter.bridge.state.diagnostics["pre_commit_gate"]["rejected_steps"] == 1
    adapter.finish()


def test_rlvr_curriculum_concentrates_budget_in_golden_zone_and_cuts_degeneracy() -> None:
    # 12 problems: 4 trivial (p=0.98), 4 impossible (p=0.02), 4 golden-zone (p=0.50).
    true_p = {
        **{f"easy_{i}": 0.98 for i in range(4)},
        **{f"hard_{i}": 0.02 for i in range(4)},
        **{f"gold_{i}": 0.50 for i in range(4)},
    }
    pids = list(true_p.keys())

    # Compare uniform round-robin vs RLVRCurriculumController over 15 steps (batch_size=4).
    rng_unif = random.Random(42)
    unif_degen = 0
    unif_groups = 0
    for step in range(15):
        batch = [pids[(step * 4 + i) % len(pids)] for i in range(4)]
        for pid in batch:
            hits = sum(1 for _ in range(8) if rng_unif.random() < true_p[pid])
            unif_groups += 1
            if hits == 0 or hits == 8:
                unif_degen += 1

    rng_curr = random.Random(42)
    ctrl = RLVRCurriculumController(min_group_size=4, max_group_size=8, exploration_bonus=0.15)
    curr_degen = 0
    curr_groups = 0
    for _ in range(15):
        plans = ctrl.select_batch(pids, batch_size=4)
        for plan in plans:
            hits = sum(1 for _ in range(plan.group_size) if rng_curr.random() < true_p[plan.problem_id])
            ctrl.update(plan.problem_id, correct_count=hits, total_count=plan.group_size)
            curr_groups += 1
            if hits == 0 or hits == plan.group_size:
                curr_degen += 1

    unif_degen_rate = unif_degen / unif_groups
    curr_degen_rate = curr_degen / curr_groups
    assert curr_degen_rate < unif_degen_rate * 0.5  # >50% reduction in degenerate groups!

    # After learning difficulty, golden problems receive max_group_size while saturated get min_group_size.
    assert ctrl.allocate_group_size("gold_0") == 8
    assert ctrl.allocate_group_size("easy_0") == 4
    assert ctrl.allocate_group_size("hard_0") == 4
    assert ctrl.summary()["golden_zone_count"] >= 4
