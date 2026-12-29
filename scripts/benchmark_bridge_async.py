#!/usr/bin/env python3
"""Micro-benchmark comparing synchronous vs asynchronous Bridge.observe_step().

Simulates a slow advisor agent (e.g., local/cloud LLM latency) and measures
per-step wall-clock latency (P50 / P95 / total) for synchronous vs asynchronous
control-plane execution.
"""

from __future__ import annotations

import argparse
import json
import statistics
import tempfile
import time
from pathlib import Path
from typing import Any

from wetrain import AgentDecision, BaseAgent, Experiment, InterventionPolicy


class _SimulatedSlowAdvisor(BaseAgent):
    name = "simulated-slow-advisor"

    def __init__(self, latency_ms: float) -> None:
        super().__init__()
        self.latency_seconds = latency_ms / 1000.0
        self.decide_calls = 0

    def observe(self, state: Any) -> None:
        self._lr = state.learning_rate

    def decide(self, graph: Any, state: Any) -> AgentDecision | None:
        self.decide_calls += 1
        time.sleep(self.latency_seconds)
        if state.learning_rate is None:
            return None
        return AgentDecision(
            action="adjust_learning_rate",
            reason="simulated advisor decay",
            payload={"learning_rate": max(1e-4, float(state.learning_rate) * 0.95)},
        )

    def apply(self, graph: Any, mutations: Any, decision: AgentDecision) -> None:
        mutations.set_learning_rate(decision.payload["learning_rate"])


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, int(round((pct / 100.0) * (len(sorted_vals) - 1))))
    return sorted_vals[idx]


def _run_mode(*, async_enabled: bool, steps: int, agent_latency_ms: float, decision_interval: int) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="wetrain-async-bench-") as tmp:
        agent = _SimulatedSlowAdvisor(latency_ms=agent_latency_ms)
        exp = (
            Experiment("bench-bridge-async", artifact_dir=Path(tmp), enable_checkpoints=False)
            .model("m", w=1.0)
            .optimizer("sgd", learning_rate=0.1)
            .goal(primary_metric="loss", direction="min", target=0.0, max_steps=steps)
            .interventions(InterventionPolicy.learning_rate(max_calls=steps, min_lr=1e-4, max_lr=1.0))
            .agent(agent)
        )
        if async_enabled:
            exp.async_agents(
                enabled=True,
                decision_interval=decision_interval,
                max_pending_states=1,
                drain_on_shutdown=True,
            )
        bridge = exp.bridge()

        step_ms: list[float] = []
        t_start = time.perf_counter()
        for step in range(1, steps + 1):
            t0 = time.perf_counter()
            bridge.observe_step(
                step=step,
                metrics={"loss": 1.0 / (step + 1)},
                optimization={"learning_rate": bridge.learning_rate() or 0.1},
            )
            step_ms.append((time.perf_counter() - t0) * 1000.0)
        loop_total_ms = (time.perf_counter() - t_start) * 1000.0
        stats = bridge.async_agent_stats()
        bridge.finish()

        sorted_ms = sorted(step_ms)
        return {
            "mode": "async" if async_enabled else "sync",
            "steps": steps,
            "agent_latency_ms": agent_latency_ms,
            "decision_interval": decision_interval if async_enabled else 1,
            "loop_total_ms": round(loop_total_ms, 3),
            "step_p50_ms": round(_percentile(sorted_ms, 50), 3),
            "step_p95_ms": round(_percentile(sorted_ms, 95), 3),
            "step_mean_ms": round(statistics.mean(step_ms), 3),
            "decide_calls": agent.decide_calls,
            "interventions": int(sum(bridge.intervention_tracker.counts.values())),
            "async_stats": stats,
        }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark sync vs async Bridge.observe_step() overhead.")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--agent-latency-ms", type=float, default=15.0)
    parser.add_argument("--decision-interval", type=int, default=2)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    sync_res = _run_mode(
        async_enabled=False,
        steps=args.steps,
        agent_latency_ms=args.agent_latency_ms,
        decision_interval=1,
    )
    async_res = _run_mode(
        async_enabled=True,
        steps=args.steps,
        agent_latency_ms=args.agent_latency_ms,
        decision_interval=args.decision_interval,
    )
    speedup = sync_res["loop_total_ms"] / max(0.001, async_res["loop_total_ms"])
    report = {"sync": sync_res, "async": async_res, "loop_speedup_x": round(speedup, 2)}

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"Bridge Sync vs Async Overhead (steps={args.steps}, simulated advisor={args.agent_latency_ms}ms)")
        print(f"{'Mode':8s} | {'Loop Total (ms)':15s} | {'P50 (ms)':10s} | {'P95 (ms)':10s} | {'Decides':7s} | {'Interv.':7s}")
        print("-" * 72)
        for row in (sync_res, async_res):
            print(
                f"{row['mode']:8s} | {row['loop_total_ms']:15.2f} | {row['step_p50_ms']:10.3f} | "
                f"{row['step_p95_ms']:10.3f} | {row['decide_calls']:7d} | {row['interventions']:7d}"
            )
        print(f"\nNon-blocking loop speedup: {speedup:.2f}x")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
