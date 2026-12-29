"""Unit tests for Phase 2 Batch 1: FlightRecorder/Replay, Primal-Dual/Pareto, CollapseMonitor."""

from __future__ import annotations

from pathlib import Path

from wetrain.agents import CollapseMonitorConfig, CollapseSpectralMonitor
from wetrain.governance import (
    FlightRecorder,
    FlightReplayer,
    PreCommitGatePolicy,
)
from wetrain.orchestration.pareto_primal_dual import (
    DualConstraint,
    ParetoCandidate,
    ParetoFrontierSelector,
    PrimalDualController,
)


def test_flight_recorder_and_what_if_replay_early_catch(tmp_path: Path) -> None:
    log_path = tmp_path / "run_crash.wtflight.jsonl"
    recorder = FlightRecorder(log_path)

    # Simulate an unguarded 6-step run where KL drifts from step 3 onward and never rejected.
    trajectory = [
        (1, 0.69, 0.01),
        (2, 0.68, 0.04),
        (3, 0.72, 0.25),
        (4, 1.50, 2.50),
        (5, 18.0, 40.0),
        (6, 500.0, 2500.0),
    ]
    for step, loss, kl in trajectory:
        recorder.record(
            step=step,
            learning_rate=2e-4,
            metrics={"loss": loss, "dpo/kl_penalty": kl},
            anchor_path=f"trio://anchor-s{step}",
        )
    assert recorder.records_written == 6
    assert len(FlightRecorder.load(log_path)) == 6

    # Zero-GPU What-If Replay with strict PreCommitGate catches the drift at step 3!
    replayer = FlightReplayer()
    report = replayer.replay(
        log_path,
        candidate_policy=PreCommitGatePolicy(max_kl=0.10, kl_metric="dpo/kl_penalty"),
    )
    assert report.total_steps == 6
    assert report.original_first_reject_step is None
    assert report.candidate_first_reject_step == 3
    assert report.lead_steps == 3  # step 6 - step 3
    assert report.estimated_saved_steps == 3
    assert abs(report.estimated_saved_step_ratio - 0.5) < 1e-12
    assert report.candidate_rollback_count == 4
    md = report.to_markdown()
    assert "What-If Flight Replay Report" in md
    assert "50.0%" in md


def test_primal_dual_controller_adapts_multipliers_and_persists_state() -> None:
    ctrl = PrimalDualController(
        [
            DualConstraint(
                name="kl",
                metric="kl_penalty",
                target_limit=0.10,
                dual_lr=0.10,
                initial_lambda=0.05,
                max_lambda=2.0,
            ),
            DualConstraint(
                name="length",
                metric="mean_response_len",
                target_limit=512.0,
                dual_lr=0.10,
                initial_lambda=0.01,
                max_lambda=1.0,
            ),
        ]
    )
    # Violate both constraints -> multipliers must rise.
    u1 = ctrl.update({"kl_penalty": 0.30, "mean_response_len": 1024.0})
    assert u1.multipliers["kl"] > 0.05
    assert u1.multipliers["length"] > 0.01
    assert u1.total_penalty > 0.0

    # Satisfy both constraints -> multipliers must relax downward (never below min_lambda=0).
    prev_kl = u1.multipliers["kl"]
    prev_len = u1.multipliers["length"]
    u2 = ctrl.update({"kl_penalty": 0.02, "mean_response_len": 200.0})
    assert 0.0 <= u2.multipliers["kl"] < prev_kl
    assert 0.0 <= u2.multipliers["length"] < prev_len
    assert u2.total_penalty == 0.0

    # Checkpoint state_dict roundtrip.
    saved = ctrl.state_dict()
    restored = PrimalDualController(
        [
            DualConstraint(name="kl", metric="kl_penalty", target_limit=0.10),
            DualConstraint(name="length", metric="mean_response_len", target_limit=512.0),
        ]
    )
    restored.load_state_dict(saved)
    assert restored.multipliers == ctrl.multipliers


def test_pareto_frontier_selector_extracts_front_and_switches_by_preference() -> None:
    selector = ParetoFrontierSelector(
        objectives={
            "reward": "maximize",
            "kl_penalty": "minimize",
            "tokens": "minimize",
        }
    )
    candidates = [
        ParetoCandidate("high_quality", {"reward": 0.90, "kl_penalty": 0.14, "tokens": 600.0}),
        ParetoCandidate("balanced", {"reward": 0.78, "kl_penalty": 0.06, "tokens": 300.0}),
        ParetoCandidate("low_cost", {"reward": 0.55, "kl_penalty": 0.02, "tokens": 120.0}),
        # Strictly dominated by 'balanced' on every single dimension:
        ParetoCandidate("dominated_bad", {"reward": 0.60, "kl_penalty": 0.10, "tokens": 450.0}),
    ]

    res_quality = selector.select(candidates, weights={"reward": 0.8, "kl_penalty": 0.1, "tokens": 0.1})
    assert {c.name for c in res_quality.pareto_front} == {"high_quality", "balanced", "low_cost"}
    assert [c.name for c in res_quality.dominated] == ["dominated_bad"]
    assert res_quality.recommended is not None
    assert res_quality.recommended.name == "high_quality"

    res_cost = selector.select(candidates, weights={"reward": 0.1, "kl_penalty": 0.45, "tokens": 0.45})
    assert res_cost.recommended is not None
    assert res_cost.recommended.name == "low_cost"


def test_collapse_spectral_monitor_detects_entropy_repetition_and_tool_stall() -> None:
    monitor = CollapseSpectralMonitor(
        CollapseMonitorConfig(
            min_entropy=0.20,
            max_entropy_drop_per_step=0.25,
            min_compression_ratio=0.30,
            min_distinct_4gram_ratio=0.40,
            max_tool_stall_rate=0.35,
        )
    )

    healthy_cot = (
        "First, factor the quadratic polynomial x^2 - 5x + 6 = (x - 2)(x - 3). "
        "Next, substitute each root back into the original equation to verify both yield zero. "
        "Therefore, the solution set is {2, 3}."
    )
    r1 = monitor.observe(step=1, entropy=1.20, rollout_texts=[healthy_cot], tool_stall_rate=0.05)
    assert r1.severity == "healthy"
    assert r1.recommended_action == "hold"

    # Mild tool stall triggers early warning -> boost_exploration.
    r2 = monitor.observe(step=2, entropy=1.10, rollout_texts=[healthy_cot], tool_stall_rate=0.50)
    assert r2.severity == "warning"
    assert r2.recommended_action == "boost_exploration"
    assert any("agentic_tool_stall" in s for s in r2.signals)

    # Accelerating entropy drop + repetitive CoT loop triggers critical -> trigger_shadow_fork.
    loop_cot = ("Wait let me double check this step again carefully. " * 25).strip()
    r3 = monitor.observe(step=3, entropy=0.12, rollout_texts=[loop_cot], tool_stall_rate=0.10)
    assert r3.severity == "critical"
    assert r3.recommended_action == "trigger_shadow_fork"
    assert any("entropy_floor_breach" in s for s in r3.signals)
    assert any("cot_repetition_compression" in s for s in r3.signals)
    assert any("cot_low_ngram_diversity" in s for s in r3.signals)
