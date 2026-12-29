#!/usr/bin/env python3
"""P2 Benchmark: Collapse Spectral Monitor Lead-Time & Zero-GPU What-If Replay Fidelity.

Quantifies two outer-loop / observability claims for the WeTrain arXiv Technical Report (H4/H5):
1. ``CollapseSpectralMonitor`` Lead-Time: steps of early warning before reward collapse,
   zero-false-positive rate on healthy trajectories, and per-step microsecond cost.
2. ``FlightReplayer`` What-If Policy Replay: 100% deterministic fidelity against live
   ``PreCommitGate`` evaluation across 6 candidate ``max_kl`` thresholds with sub-millisecond
   zero-GPU replay latency.

Usage::

    PYTHONPATH=src python scripts/benchmark_collapse_and_replay.py
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from time import perf_counter
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from wetrain.agents.collapse_monitor import CollapseSpectralMonitor  # noqa: E402
from wetrain.governance import FlightRecorder, PreCommitGate, PreCommitGatePolicy  # noqa: E402
from wetrain.governance.flight_recorder import FlightReplayer  # noqa: E402


def run_collapse_lead_time_benchmark() -> dict[str, Any]:
    """Simulate a 20-step RLVR trajectory degrading into repetition/entropy collapse."""
    monitor = CollapseSpectralMonitor()
    collapse_step = 14  # Reward/accuracy collapses at step 14
    first_warn_step: int | None = None
    first_crit_step: int | None = None
    healthy_fp = 0
    healthy_steps = 7
    latencies_ms: list[float] = []
    trajectory_trace: list[dict[str, Any]] = []

    healthy_pool = [
        "Step 1: Factor x^2 - 5x + 6 = (x-2)(x-3). Therefore roots are 2 and 3. \\boxed{2,3}",
        "Step 1: Apply Cauchy-Schwarz inequality to bound the sum cleanly. Final value \\boxed{14}.",
        "Step 1: Compute derivative f'(x) = 3x^2 - 12x, set to zero for critical points x=0,4. \\boxed{4}",
        "Step 1: Use modular arithmetic mod 7: 3^6 = 1 (mod 7), hence remainder is 5. \\boxed{5}",
    ]

    for step in range(1, 21):
        if step <= healthy_steps:
            texts = [f"Problem {step}-{i}: {healthy_pool[(step + i) % len(healthy_pool)]}" for i in range(4)]
            entropy = 1.45 - 0.02 * step
            reward = 0.72
        elif step < collapse_step:
            # Early onset: entropy drops acceleratingly and reasoning phrases begin looping
            rep_n = (step - healthy_steps) * 4
            loop_chunk = "Wait, let me re-verify the equation carefully. " * rep_n
            texts = [f"Step 1: {loop_chunk}So the answer might be 7." for _ in range(4)]
            entropy = max(0.25, 1.30 - 0.16 * (step - healthy_steps))
            reward = 0.65 - 0.03 * (step - healthy_steps)
        else:
            # Full collapse: degenerate repetition loop and reward crash
            loop_chunk = "Let us check again. " * 35
            texts = [loop_chunk for _ in range(4)]
            entropy = 0.08
            reward = 0.05

        t0 = perf_counter()
        rep = monitor.observe(step=step, rollout_texts=texts, entropy=entropy)
        latencies_ms.append((perf_counter() - t0) * 1000.0)

        if step <= healthy_steps and rep.severity != "healthy":
            healthy_fp += 1
        if first_warn_step is None and rep.severity in {"warning", "critical"}:
            first_warn_step = step
        if first_crit_step is None and rep.severity == "critical":
            first_crit_step = step
        trajectory_trace.append(
            {
                "step": step,
                "severity": rep.severity,
                "reward": round(reward, 3),
                "entropy": round(entropy, 3),
            }
        )

    lead_time_warn = (collapse_step - first_warn_step) if first_warn_step is not None else 0
    lead_time_crit = (collapse_step - first_crit_step) if first_crit_step is not None else 0
    return {
        "collapse_step": collapse_step,
        "first_warning_step": first_warn_step,
        "first_critical_step": first_crit_step,
        "warning_lead_time_steps": lead_time_warn,
        "critical_lead_time_steps": lead_time_crit,
        "healthy_fpr": round(healthy_fp / max(1, healthy_steps), 4),
        "mean_observe_ms": round(sum(latencies_ms) / max(1, len(latencies_ms)), 4),
    }


def run_what_if_replay_fidelity_benchmark() -> dict[str, Any]:
    """Record a 50-step flight log with 4 KL spikes and sweep 6 candidate policies."""
    kl_spikes = {10: 0.12, 20: 0.28, 30: 0.85, 40: 4.20}
    step_metrics_list = [
        {"kl": kl_spikes.get(s, 0.03), "loss": 0.65 if s not in kl_spikes else 2.5}
        for s in range(1, 51)
    ]

    with tempfile.TemporaryDirectory(prefix="wetrain_replay_bench_") as tmp:
        log_path = Path(tmp) / "run.wtflight.jsonl"
        recorder = FlightRecorder(log_path)
        base_gate = PreCommitGate(PreCommitGatePolicy(max_kl=0.50, kl_metric="kl", anchor_interval_steps=5))
        base_gate.record_anchor(step=0, path="anchor-0")
        for step, metrics in enumerate(step_metrics_list, start=1):
            dec = base_gate.evaluate(step=step, metrics=metrics)
            if dec.commit and dec.should_save_anchor:
                base_gate.record_anchor(step=step, path=f"anchor-{step}")
            elif not dec.commit and dec.should_rollback:
                base_gate.reset_reject_streak()
            recorder.record(step=step, learning_rate=4e-5, metrics=metrics, decision=dec)

        replayer = FlightReplayer()
        thresholds = [0.10, 0.20, 0.30, 0.50, 1.00, 5.00]
        sweep_results: list[dict[str, Any]] = []
        exact_matches = 0
        replay_latencies_ms: list[float] = []

        for thresh in thresholds:
            cand_policy = PreCommitGatePolicy(max_kl=thresh, kl_metric="kl", anchor_interval_steps=5)
            # Ground-truth online gate simulation
            live_gate = PreCommitGate(cand_policy)
            live_gate.record_anchor(step=0, path="anchor-0")
            live_rejects: list[int] = []
            for step, metrics in enumerate(step_metrics_list, start=1):
                d = live_gate.evaluate(step=step, metrics=metrics)
                if d.commit and d.should_save_anchor:
                    live_gate.record_anchor(step=step, path=f"anchor-{step}")
                elif not d.commit:
                    live_rejects.append(step)
                    if d.should_rollback:
                        live_gate.reset_reject_streak()

            # Zero-GPU offline What-If Replay
            t0 = perf_counter()
            diff_rep = replayer.replay(log_path, candidate_policy=cand_policy)
            rep_ms = (perf_counter() - t0) * 1000.0
            replay_latencies_ms.append(rep_ms)

            replay_rejects = [o.step for o in diff_rep.step_outcomes if not o.candidate_committed]
            matched = replay_rejects == live_rejects
            if matched:
                exact_matches += 1
            sweep_results.append(
                {
                    "max_kl": thresh,
                    "live_reject_steps": live_rejects,
                    "replay_reject_steps": replay_rejects,
                    "exact_match": matched,
                    "replay_ms": round(rep_ms, 3),
                }
            )

    return {
        "flight_steps": 50,
        "policies_swept": len(thresholds),
        "exact_fidelity_rate": round(exact_matches / len(thresholds), 4),
        "mean_replay_ms": round(sum(replay_latencies_ms) / max(1, len(replay_latencies_ms)), 3),
        "sweep": sweep_results,
    }


def main() -> int:
    report = {
        "collapse_lead_time": run_collapse_lead_time_benchmark(),
        "what_if_replay_fidelity": run_what_if_replay_fidelity_benchmark(),
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
