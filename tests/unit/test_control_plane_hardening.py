"""Hardening, adversarial edge-case, and full-stack closed-loop tests."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from wetrain.agents import (
    AdvisorProposal,
    AsyncNeuroSymbolicAdvisor,
    SymbolicGatePolicy,
)
from wetrain.governance import PreCommitGate, PreCommitGatePolicy
from wetrain.memory import ExperimentMemory
from wetrain.memory.causal_prior import CausalPriorAdvisor
from wetrain.orchestration.rlvr_curriculum import RLVRCurriculumController
from wetrain.orchestration.shadow_fork import ShadowBranchSpec, ShadowForkOrchestrator


def test_pre_commit_gate_handles_negative_rl_loss_and_ping_pong_fallback() -> None:
    gate = PreCommitGate(PreCommitGatePolicy(max_kl=0.1, max_loss_ratio=4.0))
    with pytest.raises(ValueError, match="non-empty"):
        gate.record_anchor(step=0, path="   ")

    gate.record_anchor(step=1, path="anchor://slot-a")
    gate.record_anchor(step=2, path="anchor://slot-b")
    assert gate.active_anchor == (2, "anchor://slot-b")
    assert gate.previous_anchor == (1, "anchor://slot-a")

    # Negative RL/GSPO losses must NOT trigger false loss_spike rejections.
    d1 = gate.evaluate(step=3, metrics={"loss": -0.002, "dpo/kl_penalty": 0.01})
    d2 = gate.evaluate(step=4, metrics={"loss": -0.050, "dpo/kl_penalty": 0.01})
    assert d1.commit is True and d2.commit is True

    # Promote previous Ping-Pong slot when active anchor is unusable.
    fallback = gate.promote_previous_anchor()
    assert fallback == (1, "anchor://slot-a")
    assert gate.active_anchor == (1, "anchor://slot-a")

    # Reset reject streak works cleanly after rollback.
    gate.evaluate(step=5, metrics={"loss": 1.0, "dpo/kl_penalty": 9.0})
    gate.reset_reject_streak()
    assert gate._consecutive_rejects == 0


def test_rlvr_curriculum_dedup_empty_and_checkpoint_roundtrip() -> None:
    ctrl = RLVRCurriculumController(min_group_size=2, max_group_size=8)
    assert ctrl.select_batch([], batch_size=4) == []

    # Duplicate problem IDs in input must not be duplicated in the returned batch.
    plans = ctrl.select_batch(["p1", "p1", "p2", "p2", "p3"], batch_size=5)
    assert [p.problem_id for p in plans] == ["p1", "p2", "p3"]

    ctrl.update("p1", correct_count=8, total_count=8)  # saturated easy
    ctrl.update("p2", correct_count=4, total_count=8)  # golden zone
    ctrl.update("p3", correct_count=0, total_count=8)  # saturated hard

    saved = ctrl.state_dict()
    restored = RLVRCurriculumController(min_group_size=2, max_group_size=8)
    restored.load_state_dict(saved)

    assert restored.summary() == ctrl.summary()
    assert restored.allocate_group_size("p2") == 8
    assert restored.allocate_group_size("p1") == 2
    assert restored.allocate_group_size("p3") == 2


def test_shadow_fork_validation_and_async_branch_timeout_isolation() -> None:
    orch = ShadowForkOrchestrator(
        objective_metric="margin",
        objective_mode="maximize",
        constraints={"kl_penalty": ("<=", 0.15)},
        branch_timeout_seconds=0.05,
    )
    with pytest.raises(ValueError, match="at least one"):
        orch.run(anchor_path="trio://a", branches=[], branch_runner=lambda _a, _s: {})

    with pytest.raises(ValueError, match="Duplicate"):
        orch.run(
            anchor_path="trio://a",
            branches=[ShadowBranchSpec("dup", {}), ShadowBranchSpec("dup", {})],
            branch_runner=lambda _a, _s: {},
        )

    async def _runner(_anchor: str, spec: ShadowBranchSpec) -> dict[str, Any]:
        if spec.name == "hung_branch":
            await asyncio.sleep(0.5)
            return {"metrics": {"margin": 99.0, "kl_penalty": 0.01}}
        await asyncio.sleep(0.005)
        return {"metrics": {"margin": 0.12, "kl_penalty": 0.03}}

    decision = asyncio.run(
        orch.run_async(
            anchor_path="trio://anchor",
            branches=[
                ShadowBranchSpec("hung_branch", {"lr": 1e-4}),
                ShadowBranchSpec("healthy_branch", {"lr": 2e-5}),
            ],
            branch_runner=_runner,
        )
    )
    assert decision.winner is not None
    assert decision.winner.name == "healthy_branch"
    hung = next(b for b in decision.branches if b.name == "hung_branch")
    assert hung.feasible is False
    assert any(r.startswith("timeout:") for r in hung.violation_reasons)


def test_causal_prior_deduplicates_candidates_at_tight_bounds(tmp_path: Path) -> None:
    mem = ExperimentMemory(tmp_path / "tight.jsonl")
    orch = ShadowForkOrchestrator(
        objective_metric="margin",
        constraints={"kl_penalty": ("<=", 0.1)},
        memory=mem,
    )
    orch.run(
        anchor_path="trio://a",
        branches=[ShadowBranchSpec("failed_tiny", {"lr": 1e-6})],
        branch_runner=lambda _a, _s: {"metrics": {"margin": 0.1, "kl_penalty": 5.0}},
    )
    prior = CausalPriorAdvisor(min_lr=1e-6, max_lr=1e-4, max_kl=0.1).recommend(mem)
    assert prior.safe_lr_ceiling == 1e-6
    assert prior.recommended_lr == 1e-6
    lrs = [float(b.config["lr"]) for b in prior.shadow_candidates]
    assert len(lrs) == len(set(lrs)) == 1
    assert lrs[0] == 1e-6


def test_neuro_symbolic_verifies_shadow_fork_lrs_and_context_manager_shutdown() -> None:
    def _bad_shadow_llm(step: int, _hist: Any, _lr: float, _prior: Any) -> AdvisorProposal:
        return AdvisorProposal(
            step=step,
            action="trigger_shadow_fork",
            confidence=0.95,
            diagnosis="Fork with absurd LR",
            suggested_shadow_lrs=[1e-5, 50.0],
        )

    with AsyncNeuroSymbolicAdvisor(
        diagnosis_fn=_bad_shadow_llm,
        policy=SymbolicGatePolicy(min_lr=1e-6, max_lr=1e-4, min_confidence=0.7),
    ) as advisor:
        advisor.submit_telemetry(step=1, metrics={"loss": 0.7}, current_lr=2e-5)
        assert advisor.poll_verified(wait=True, timeout=2.0) is None
        assert len(advisor.audit_log) == 1
        assert any("shadow_lr_out_of_bounds" in r for r in advisor.audit_log[0].rejection_reasons)

    # After context exit, close() is idempotent and submit_telemetry safely returns False.
    advisor.close()
    assert advisor.submit_telemetry(step=2, metrics={"loss": 0.7}, current_lr=2e-5) is False


def test_full_5_module_self_evolving_closed_loop(tmp_path: Path) -> None:
    """End-to-end integration of Curriculum + PreCommitGate + ShadowFork + CausalPrior + NeuroSymbolic."""
    mem_path = tmp_path / "full_loop_memory.jsonl"
    memory = ExperimentMemory(mem_path)
    curriculum = RLVRCurriculumController(min_group_size=2, max_group_size=8)
    gate = PreCommitGate(PreCommitGatePolicy(max_kl=0.15, kl_metric="kl_penalty"))
    gate.record_anchor(step=0, path="trio://anchor-step-0")

    # 1. Curriculum prioritizes golden-zone problems.
    curriculum.update("easy", correct_count=8, total_count=8)
    curriculum.update("golden", correct_count=4, total_count=8)
    batch = curriculum.select_batch(["easy", "golden"], batch_size=2)
    assert batch[0].problem_id == "golden" and batch[0].group_size == 8

    # 2. PreCommitGate blocks an acute KL spike before optim_step.
    spike = gate.evaluate(step=1, metrics={"loss": 12.0, "kl_penalty": 25.0})
    assert spike.commit is False and spike.should_rollback is True
    assert spike.safe_anchor_path == "trio://anchor-step-0"

    # 3. ShadowFork explores 3 LRs from the safe anchor and persists to ExperimentMemory.
    orch = ShadowForkOrchestrator(
        objective_metric="margin",
        objective_mode="maximize",
        constraints={"kl_penalty": ("<=", 0.15)},
        branch_timeout_seconds=1.0,
        memory=memory,
    )
    d1 = orch.run(
        anchor_path="trio://anchor-step-0",
        branches=[
            ShadowBranchSpec("lr_2e-4", {"lr": 2e-4}),
            ShadowBranchSpec("lr_5e-5", {"lr": 5e-5}),
            ShadowBranchSpec("lr_1e-5", {"lr": 1e-5}),
        ],
        branch_runner=lambda _a, s: {
            "metrics": {
                "margin": 0.25 if s.config["lr"] == 2e-4 else (0.08 if s.config["lr"] == 5e-5 else 0.05),
                "kl_penalty": 10.0 if s.config["lr"] == 2e-4 else (0.30 if s.config["lr"] == 5e-5 else 0.08),
            }
        },
    )
    assert d1.winner is not None and d1.winner.name == "lr_1e-5"

    # 4. CausalPriorAdvisor extracts safe ceiling (3e-5) and prunes next fork candidates.
    prior = CausalPriorAdvisor(max_kl=0.15, ceiling_safety_factor=0.6).recommend(memory)
    assert prior.safe_lr_ceiling is not None and abs(prior.safe_lr_ceiling - 3e-5) < 1e-12
    assert all(float(b.config["lr"]) <= 3e-5 + 1e-12 for b in prior.shadow_candidates)

    # 5. AsyncNeuroSymbolicAdvisor consumes causal_prior and recommends reducing an unsafe LR.
    with AsyncNeuroSymbolicAdvisor(
        policy=SymbolicGatePolicy(min_lr=1e-6, max_lr=5e-4, max_relative_lr_ratio=5.0),
    ) as advisor:
        advisor.submit_telemetry(
            step=2,
            metrics={"loss": 0.68, "kl_penalty": 0.09},
            current_lr=4e-5,  # exceeds causal ceiling 3e-5
            causal_prior=prior,
        )
        verified = advisor.poll_verified(wait=True, timeout=2.0)
        assert verified is not None and verified.verified is True
        assert verified.proposal.action == "adjust_learning_rate"
        assert verified.clamped_lr is not None and verified.clamped_lr <= 3e-5
