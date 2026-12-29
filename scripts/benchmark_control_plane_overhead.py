#!/usr/bin/env python3
"""Microbenchmark for WeTrain Control-Plane Hot-Path Latency (p50/p95/p99).

Measures per-step latency overhead across all core control-plane primitives:
- ExperimentBridge.observe_step
- PreCommitGate.evaluate
- RLVRCurriculumController.select_batch + update
- CollapseSpectralMonitor.observe
- FlightRecorder.record (real JSONL disk flush)
- Full combined end-to-end control-plane step overhead

Usage::

    PYTHONPATH=src python scripts/benchmark_control_plane_overhead.py --steps 5000
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from time import perf_counter

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from wetrain import Experiment, InterventionPolicy, KLDivergenceGuard  # noqa: E402
from wetrain.agents.collapse_monitor import CollapseSpectralMonitor  # noqa: E402
from wetrain.governance import FlightRecorder, PreCommitGate, PreCommitGatePolicy  # noqa: E402
from wetrain.orchestration.rlvr_curriculum import RLVRCurriculumController  # noqa: E402


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, int(round((pct / 100.0) * (len(sorted_vals) - 1)))))
    return sorted_vals[idx]


def _summarize_ms(latencies_ms: list[float]) -> dict[str, float]:
    s = sorted(latencies_ms)
    return {
        "mean_ms": round(sum(s) / max(1, len(s)), 4),
        "p50_ms": round(_percentile(s, 50.0), 4),
        "p95_ms": round(_percentile(s, 95.0), 4),
        "p99_ms": round(_percentile(s, 99.0), 4),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="WeTrain Control-Plane Hot-Path Latency Microbenchmark.")
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--rlvr-step-wall-s", type=float, default=30.0, help="Reference GPU step wall-clock seconds.")
    args = parser.parse_args(argv)

    sample_rollouts = [
        "Step 1: Let x = 7. Step 2: 3x + 5 = 26. Therefore the final answer is \\boxed{26}.",
        "Step 1: Factor the quadratic (x - 3)(x + 4) = 0. So x = 3 or x = -4. \\boxed{3}",
        "Step 1: Integrate 2x from 0 to 5 to obtain 25. \\boxed{25}",
        "Step 1: Apply Pythagoras a^2 + b^2 = c^2 => 9 + 16 = 25 => c = 5. \\boxed{5}",
    ]
    problem_ids = [f"math_{i}" for i in range(64)]

    obs_ms: list[float] = []
    gate_ms: list[float] = []
    curr_ms: list[float] = []
    spec_ms: list[float] = []
    rec_ms: list[float] = []
    e2e_ms: list[float] = []

    with tempfile.TemporaryDirectory(prefix="wetrain_overhead_") as tmp:
        exp = (
            Experiment("overhead-bench", artifact_dir=Path(tmp), enable_checkpoints=False)
            .model("Qwen/Qwen4-35B-A3B")
            .optimizer("adamw", learning_rate=4e-5)
            .goal(primary_metric="train/pass_rate", direction="max", target=1.0, max_steps=args.steps + 10)
            .interventions(InterventionPolicy.learning_rate(max_calls=10, cooldown_steps=5, min_lr=1e-5, max_lr=4e-5))
            .agent(KLDivergenceGuard(max_kl=0.25, metric="actor/kl", reduce_factor=0.5, min_lr=1e-5, cooldown_steps=5))
        )
        bridge = exp.bridge()
        gate = PreCommitGate(PreCommitGatePolicy(max_kl=0.25, kl_metric="actor/kl", anchor_interval_steps=10))
        gate.record_anchor(step=0, path="anchor-0")
        curr = RLVRCurriculumController(min_group_size=2, max_group_size=6)
        spec = CollapseSpectralMonitor()
        recorder = FlightRecorder(Path(tmp) / "overhead.wtflight.jsonl")

        for step in range(1, args.steps + 1):
            metrics = {"train/pass_rate": 0.65, "actor/loss": 0.004, "actor/kl": 0.008}
            t_all = perf_counter()

            t0 = perf_counter()
            plans = curr.select_batch(problem_ids, batch_size=3)
            for p in plans:
                curr.update(p.problem_id, correct_count=3, total_count=p.group_size)
            curr_ms.append((perf_counter() - t0) * 1000.0)

            t0 = perf_counter()
            spec.observe(step=step, rollout_texts=sample_rollouts)
            spec_ms.append((perf_counter() - t0) * 1000.0)

            t0 = perf_counter()
            dec = gate.evaluate(step=step, metrics=metrics)
            gate_ms.append((perf_counter() - t0) * 1000.0)

            t0 = perf_counter()
            bridge.observe_step(step=step, metrics=metrics)
            obs_ms.append((perf_counter() - t0) * 1000.0)

            t0 = perf_counter()
            recorder.record(step=step, learning_rate=4e-5, metrics=metrics, decision=dec)
            rec_ms.append((perf_counter() - t0) * 1000.0)

            e2e_ms.append((perf_counter() - t_all) * 1000.0)

        bridge.finish()

    e2e_summary = _summarize_ms(e2e_ms)
    overhead_pct = (e2e_summary["mean_ms"] / (args.rlvr_step_wall_s * 1000.0)) * 100.0
    report = {
        "steps": args.steps,
        "reference_rlvr_step_s": args.rlvr_step_wall_s,
        "components": {
            "observe_step": _summarize_ms(obs_ms),
            "pre_commit_gate": _summarize_ms(gate_ms),
            "rlvr_curriculum": _summarize_ms(curr_ms),
            "collapse_spectral_monitor": _summarize_ms(spec_ms),
            "flight_recorder_jsonl": _summarize_ms(rec_ms),
            "end_to_end_control_plane": e2e_summary,
        },
        "end_to_end_overhead_pct_of_rlvr_step": round(overhead_pct, 6),
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
