"""Unit tests for CausalPriorAdvisor and AsyncNeuroSymbolicAdvisor."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from wetrain.agents import (
    AdvisorProposal,
    AsyncNeuroSymbolicAdvisor,
    SymbolicGatePolicy,
)
from wetrain.memory import ExperimentMemory
from wetrain.memory.causal_prior import CausalPriorAdvisor
from wetrain.orchestration.shadow_fork import ShadowBranchSpec, ShadowForkOrchestrator


def test_causal_prior_learns_safe_ceiling_and_prunes_next_shadow_fork(tmp_path: Path) -> None:
    memory = ExperimentMemory(tmp_path / "causal_mem.jsonl")
    orchestrator = ShadowForkOrchestrator(
        objective_metric="margin",
        objective_mode="maximize",
        constraints={"kl_penalty": ("<=", 0.15)},
        memory=memory,
    )
    # Round 1 mirrors live Qwen3.5-4B shadow-fork telemetry.
    round1_branches = [
        ShadowBranchSpec(name="aggressive_2e-4", config={"lr": 2e-4}),
        ShadowBranchSpec(name="balanced_5e-5", config={"lr": 5e-5}),
        ShadowBranchSpec(name="conservative_1e-5", config={"lr": 1e-5}),
    ]

    def _round1_runner(anchor: str, spec: ShadowBranchSpec) -> dict[str, Any]:
        del anchor
        lr = float(spec.config["lr"])
        if lr >= 2e-4:
            return {"metrics": {"margin": 0.28, "kl_penalty": 33.72}}
        if lr >= 5e-5:
            return {"metrics": {"margin": 0.09, "kl_penalty": 0.29}}
        return {"metrics": {"margin": 0.046, "kl_penalty": 0.11}}

    d1 = orchestrator.run(
        anchor_path="trio://anchor-s1",
        branches=round1_branches,
        branch_runner=_round1_runner,
    )
    assert d1.winner is not None and d1.winner.name == "conservative_1e-5"

    # Extract causal prior from persisted memory.
    advisor = CausalPriorAdvisor(
        objective_metric="margin",
        objective_mode="maximize",
        kl_metric="kl_penalty",
        max_kl=0.15,
        ceiling_safety_factor=0.6,
    )
    prior = advisor.recommend(ExperimentMemory(tmp_path / "causal_mem.jsonl"))
    assert prior.rejected_count == 2
    assert prior.feasible_count == 1
    assert prior.safe_lr_ceiling is not None
    assert abs(prior.safe_lr_ceiling - 3e-5) < 1e-12  # min failed (5e-5) * 0.6
    assert prior.recommended_lr is not None and abs(prior.recommended_lr - 1e-5) < 1e-12
    assert len(prior.shadow_candidates) == 3
    # Every synthesized Round 2 candidate must strictly stay below the causal safe ceiling.
    for cand in prior.shadow_candidates:
        assert float(cand.config["lr"]) <= prior.safe_lr_ceiling + 1e-12


def test_neuro_symbolic_advisor_blocks_hallucinated_lr_and_never_blocks_loop(tmp_path: Path) -> None:
    memory = ExperimentMemory(tmp_path / "mem2.jsonl")
    # Seed one rejected high-LR record so causal ceiling = 3e-5.
    orchestrator = ShadowForkOrchestrator(
        objective_metric="margin",
        objective_mode="maximize",
        constraints={"kl_penalty": ("<=", 0.15)},
        memory=memory,
    )
    orchestrator.run(
        anchor_path="trio://a",
        branches=[ShadowBranchSpec(name="bad_5e-5", config={"lr": 5e-5})],
        branch_runner=lambda _a, _s: {"metrics": {"margin": 0.1, "kl_penalty": 0.5}},
    )
    prior = CausalPriorAdvisor(max_kl=0.15, ceiling_safety_factor=0.6).recommend(memory)

    # 1. Hallucinated LLM tries to jump LR to 1e-2 -> symbolic gate MUST reject.
    def _hallucinating_llm(step: int, _hist: Any, _lr: float, _prior: Any) -> AdvisorProposal:
        time.sleep(0.03)
        return AdvisorProposal(
            step=step,
            action="adjust_learning_rate",
            confidence=0.99,
            diagnosis="Try huge LR!",
            target_lr=1e-2,
        )

    advisor = AsyncNeuroSymbolicAdvisor(
        diagnosis_fn=_hallucinating_llm,
        policy=SymbolicGatePolicy(min_confidence=0.7, min_lr=1e-6, max_lr=2e-4, max_relative_lr_ratio=2.5),
    )
    try:
        t0 = time.perf_counter()
        scheduled = advisor.submit_telemetry(step=1, metrics={"loss": 0.7}, current_lr=2e-5, causal_prior=prior)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert scheduled is True
        assert elapsed_ms < 25.0  # Non-blocking dispatch even though worker sleeps 30ms.
        # Second submit while worker busy returns False without blocking.
        assert advisor.submit_telemetry(step=2, metrics={"loss": 0.69}, current_lr=2e-5, causal_prior=prior) is False

        verified = advisor.poll_verified(wait=True, timeout=2.0)
        assert verified is None  # Hallucinated proposal rejected!
        assert len(advisor.audit_log) == 1
        assert advisor.audit_log[0].verified is False
        assert any("lr_out_of_bounds" in r for r in advisor.audit_log[0].rejection_reasons)
        assert any("lr_jump_too_large" in r for r in advisor.audit_log[0].rejection_reasons)
    finally:
        advisor.close()


def test_neuro_symbolic_default_heuristic_and_exception_safety(tmp_path: Path) -> None:
    del tmp_path
    # Default heuristic detects high KL and proposes safe LR halving.
    advisor = AsyncNeuroSymbolicAdvisor(
        policy=SymbolicGatePolicy(min_confidence=0.7, min_lr=1e-6, max_lr=2e-4, max_relative_lr_ratio=2.5),
    )
    try:
        advisor.submit_telemetry(step=1, metrics={"loss": 0.68, "dpo/kl_penalty": 0.20}, current_lr=4e-5)
        verified = advisor.poll_verified(wait=True, timeout=2.0)
        assert verified is not None
        assert verified.verified is True
        assert verified.proposal.action == "adjust_learning_rate"
        assert verified.clamped_lr is not None and abs(verified.clamped_lr - 2e-5) < 1e-12
    finally:
        advisor.close()

    # Backend exception is safely audited without crashing the training loop.
    def _crashing_backend(_step: int, _hist: Any, _lr: float, _prior: Any) -> AdvisorProposal:
        raise RuntimeError("simulated LLM outage")

    faulty = AsyncNeuroSymbolicAdvisor(diagnosis_fn=_crashing_backend)
    try:
        faulty.submit_telemetry(step=1, metrics={"loss": 0.7}, current_lr=2e-5)
        assert faulty.poll_verified(wait=True, timeout=2.0) is None
        assert len(faulty.audit_log) == 1
        assert "backend_exception:RuntimeError" in faulty.audit_log[0].rejection_reasons
    finally:
        faulty.close()


def test_neuro_symbolic_clamped_directional_gating_prevents_deadlock() -> None:
    # Starts above max_lr=1e-4 (lr_high=3e-4); LLM proposes 10x cut to 3e-5.
    # Default hard-reject deadlocks; clamp_to_safe_bounds=True steps safely to 1.2e-4.
    def _cut_10x(step: int, _hist: Any, _lr: float, _prior: Any) -> AdvisorProposal:
        return AdvisorProposal(
            step=step,
            action="adjust_learning_rate",
            confidence=0.9,
            diagnosis="Diverging; cut LR 10x",
            target_lr=3e-5,
        )

    strict = AsyncNeuroSymbolicAdvisor(
        diagnosis_fn=_cut_10x,
        policy=SymbolicGatePolicy(min_lr=1e-8, max_lr=1e-4, max_relative_lr_ratio=2.5),
    )
    clamped = AsyncNeuroSymbolicAdvisor(
        diagnosis_fn=_cut_10x,
        policy=SymbolicGatePolicy(
            min_lr=1e-8,
            max_lr=1e-4,
            max_relative_lr_ratio=2.5,
            clamp_to_safe_bounds=True,
        ),
    )
    try:
        strict.submit_telemetry(step=1, metrics={"loss": 2.0}, current_lr=3e-4)
        assert strict.poll_verified(wait=True, timeout=2.0) is None
        assert any("lr_jump_too_large" in r for r in strict.audit_log[0].rejection_reasons)

        clamped.submit_telemetry(step=1, metrics={"loss": 2.0}, current_lr=3e-4)
        verified = clamped.poll_verified(wait=True, timeout=2.0)
        assert verified is not None and verified.verified is True
        assert verified.clamped_lr is not None and abs(verified.clamped_lr - 1.2e-4) < 1e-12
        assert any(r.startswith("clamped:") for r in verified.rejection_reasons)
    finally:
        strict.close()
        clamped.close()

    # Low-confidence proposals are still rejected even with clamp_to_safe_bounds=True.
    def _low_conf(step: int, _hist: Any, _lr: float, _prior: Any) -> AdvisorProposal:
        return AdvisorProposal(
            step=step,
            action="adjust_learning_rate",
            confidence=0.2,
            diagnosis="Unsure",
            target_lr=1e-5,
        )

    low_conf = AsyncNeuroSymbolicAdvisor(
        diagnosis_fn=_low_conf,
        policy=SymbolicGatePolicy(min_confidence=0.65, clamp_to_safe_bounds=True),
    )
    try:
        low_conf.submit_telemetry(step=1, metrics={"loss": 0.5}, current_lr=2e-5)
        assert low_conf.poll_verified(wait=True, timeout=2.0) is None
        assert any("low_confidence" in r for r in low_conf.audit_log[0].rejection_reasons)
    finally:
        low_conf.close()

    # Starts inside envelope; moving toward max_lr clamps cleanly at max_lr.
    def _huge_spike(step: int, _hist: Any, _lr: float, _prior: Any) -> AdvisorProposal:
        return AdvisorProposal(
            step=step,
            action="adjust_learning_rate",
            confidence=0.95,
            diagnosis="Spike",
            target_lr=1e-2,
        )

    spike = AsyncNeuroSymbolicAdvisor(
        diagnosis_fn=_huge_spike,
        policy=SymbolicGatePolicy(
            min_lr=1e-8,
            max_lr=1e-4,
            max_relative_lr_ratio=2.5,
            clamp_to_safe_bounds=True,
        ),
    )
    try:
        spike.submit_telemetry(step=1, metrics={"loss": 0.5}, current_lr=6e-5)
        verified = spike.poll_verified(wait=True, timeout=2.0)
        assert verified is not None and verified.verified is True
        assert verified.clamped_lr is not None and abs(verified.clamped_lr - 1e-4) < 1e-12
    finally:
        spike.close()
