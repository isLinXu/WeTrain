"""Unit tests for Production Foundation Batch 1:
- DistributedPreCommitBarrier (multi-rank consensus & NaN/spike broadcast)
- ComputeBudgetGovernor (soft throttle, hard halt, zero-effective-progress burn)
- AnchorLifecycleManager (Ping-Pong + Top-K retention, SHA-256 verification, safe GC)
"""

from __future__ import annotations

import json
from pathlib import Path

from wetrain.governance import (
    AnchorLifecycleManager,
    ComputeBudgetGovernor,
    ComputeBudgetPolicy,
    DistributedPreCommitBarrier,
    PreCommitGate,
    PreCommitGatePolicy,
)


def test_distributed_pre_commit_barrier_consensus_on_single_rank_nan_and_spike() -> None:
    gate = PreCommitGate(PreCommitGatePolicy(max_grad_norm=5.0, grad_norm_metric="grad_norm"))
    gate.record_anchor(step=0, path="fsdp://anchor-0")

    # Step 1: all 4 ranks healthy -> unanimous commit=True
    healthy = DistributedPreCommitBarrier.evaluate_group_offline(
        gate,
        step=1,
        per_rank_metrics=[
            {"loss": 2.0, "grad_norm": 0.9, "reward": 0.4},
            {"loss": 2.1, "grad_norm": 1.1, "reward": 0.6},
            {"loss": 1.9, "grad_norm": 0.8, "reward": 0.5},
            {"loss": 2.2, "grad_norm": 1.0, "reward": 0.5},
        ],
    )
    assert len(healthy) == 4
    assert all(d.commit is True and d.should_rollback is False for d in healthy)
    assert abs(healthy[0].aggregated_metrics["grad_norm"] - 1.1) < 1e-12  # max
    assert abs(healthy[0].aggregated_metrics["reward"] - 0.5) < 1e-12  # mean

    # Step 2: ONLY rank 3 has NaN loss -> ALL 4 ranks receive identical reject + rollback + new_lr
    nan_step = DistributedPreCommitBarrier.evaluate_group_offline(
        gate,
        step=2,
        per_rank_metrics=[
            {"loss": 1.9, "grad_norm": 0.9},
            {"loss": 1.8, "grad_norm": 1.0},
            {"loss": 2.0, "grad_norm": 0.8},
            {"loss": float("nan"), "grad_norm": 0.9},
        ],
        proposed_new_lr=5e-5,
    )
    assert all(d.commit is False and d.should_rollback is True for d in nan_step)
    assert all(d.safe_anchor_path == "fsdp://anchor-0" for d in nan_step)
    assert all(d.any_rank_non_finite is True and d.failing_ranks == [3] for d in nan_step)
    assert all(d.new_lr == 5e-5 for d in nan_step)

    # Step 3: ONLY rank 2 spikes grad_norm=25.0 -> ALL 4 ranks reject unanimously
    spike_step = DistributedPreCommitBarrier.evaluate_group_offline(
        gate,
        step=3,
        per_rank_metrics=[
            {"loss": 1.8, "grad_norm": 0.7},
            {"loss": 1.9, "grad_norm": 0.8},
            {"loss": 2.0, "grad_norm": 25.0},
            {"loss": 1.8, "grad_norm": 0.9},
        ],
    )
    assert all(d.commit is False and d.should_rollback is True for d in spike_step)
    assert all(d.aggregated_metrics["grad_norm"] == 25.0 for d in spike_step)


def test_compute_budget_governor_soft_throttle_hard_halt_and_zero_progress_burn() -> None:
    gov = ComputeBudgetGovernor(
        ComputeBudgetPolicy(
            max_total_tokens=10_000,
            max_gpu_hours=1.0,
            soft_ratio=0.75,
            throttle_group_size_scale=0.5,
            throttle_max_tokens_scale=0.75,
            num_gpus=2,
        )
    )

    d1 = gov.record_step(step=1, tokens=4_000, rollouts=16, effective_samples=8, step_duration_seconds=300.0)
    assert d1.level == "ok" and not d1.should_stop
    assert d1.recommended_group_size_scale == 1.0

    # Crosses 75% token budget (8,000 / 10,000) -> throttle
    d2 = gov.record_step(step=2, tokens=4_000, rollouts=16, effective_samples=8, step_duration_seconds=300.0)
    assert d2.level == "throttle" and not d2.should_stop
    assert d2.recommended_group_size_scale == 0.5
    assert d2.recommended_max_tokens_scale == 0.75

    # Crosses 100% token budget -> halt + require_final_anchor
    d3 = gov.record_step(step=3, tokens=2_500, rollouts=8, effective_samples=4, step_duration_seconds=120.0)
    assert d3.level == "halt" and d3.should_stop and d3.require_final_anchor
    assert gov.tokens_per_effective_sample == 10_500 / 20

    # Zero-effective-progress burn guard
    burn_gov = ComputeBudgetGovernor(ComputeBudgetPolicy(max_consecutive_zero_effective_steps=3))
    assert burn_gov.record_step(step=1, tokens=500, effective_samples=0).level == "ok"
    assert burn_gov.record_step(step=2, tokens=500, effective_samples=0).level == "ok"
    halt = burn_gov.record_step(step=3, tokens=500, effective_samples=0)
    assert halt.level == "halt" and halt.should_stop
    assert any("zero_effective_progress_burn" in r for r in halt.reasons)


def test_anchor_lifecycle_manager_sha256_corruption_detection_and_safe_gc(tmp_path: Path) -> None:
    gate = PreCommitGate(PreCommitGatePolicy(max_kl=0.10))
    mgr = AnchorLifecycleManager(
        tmp_path / "anchors_meta",
        keep_ping_pong=2,
        keep_top_k=1,
        metric_mode="max",
        pre_commit_gate=gate,
    )

    # Create 4 local checkpoint directories with varying validation scores
    ckpts: list[Path] = []
    scores = [0.60, 0.92, 0.70, 0.75]  # step 2 (0.92) is Top-1 best; steps 3 & 4 are latest Ping-Pong
    recs = []
    for idx, score in enumerate(scores, start=1):
        cdir = tmp_path / f"ckpt_step_{idx}"
        cdir.mkdir()
        (cdir / "weights.bin").write_bytes(f"weights-step-{idx}-score-{score}".encode())
        ckpts.append(cdir)
        rec = mgr.register_anchor(step=idx, path=cdir, metric_name="pass_at_1", metric_value=score)
        recs.append(rec)

    # Step 1 should be garbage-collected (neither Top-1 best nor in latest 2 Ping-Pong)
    assert not ckpts[0].exists()
    assert recs[0].deleted is True

    # Step 2 (Top-1 best=0.92) + Steps 3 & 4 (latest 2 Ping-Pong) must all survive
    assert ckpts[1].exists() and ckpts[2].exists() and ckpts[3].exists()
    ok2, msg2 = mgr.verify_anchor(recs[1].anchor_id)
    assert ok2 and msg2 == "ok"

    # PreCommitGate should point to the latest anchor (step 4)
    assert gate.active_anchor == (4, str(ckpts[3]))

    # Corrupt step 4 on disk -> verify_anchor must catch SHA-256 mismatch
    (ckpts[3] / "weights.bin").write_bytes(b"corrupted-half-written-bytes")
    ok4, msg4 = mgr.verify_anchor(recs[3].anchor_id)
    assert not ok4 and "checksum mismatch" in msg4

    # Manifest file persisted with valid JSON
    manifest = json.loads(mgr.manifest_path.read_text(encoding="utf-8"))
    assert len(manifest["anchors"]) == 4
