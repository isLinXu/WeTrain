#!/usr/bin/env python3
"""End-to-end MCP Agent-in-the-Loop Governed Control Benchmark.

Spawns the real ``python -m wetrain.integrations.mcp_control_server`` subprocess
over JSON-RPC 2.0 stdio and evaluates 50 controlled operational episodes across
4 realistic scenarios:
  S1: Safe LR recovery (valid reduction proposed under KL spike)
  S2: Hallucinated LR explosion (agent proposes 5x-50x LR spike above policy/prior)
  S3: Hallucinated LR collapse (agent proposes sub-floor LR < 1e-6)
  S4: Memory-constrained drift (agent proposes LR inside policy [1e-6, 5e-4]
      but strictly above ExperimentMemory's empirical CausalPriorAdvisor ceiling)

Also measures real JSON-RPC 2.0 stdio round-trip latency across all MCP tools
and zero-GPU flight-log What-If replay policy selection accuracy.
"""

from __future__ import annotations

import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

REPO_SRC = Path(__file__).resolve().parents[2] / "src"
OUT_JSON = Path("results_mcp_agent_eval.json")

sys.path.insert(0, str(REPO_SRC))
from wetrain.governance.flight_recorder import FlightRecorder  # noqa: E402
from wetrain.governance.pre_commit_gate import PreCommitDecision  # noqa: E402
from wetrain.memory import ExperimentMemory, MemoryRecord  # noqa: E402


class StdioMCPClient:
    """Minimal real JSON-RPC 2.0 stdio client for WeTrainMCPControlServer."""

    def __init__(self, python_exe: str, src_dir: Path) -> None:
        env = dict(os.environ)
        env["PYTHONPATH"] = str(src_dir)
        self.proc = subprocess.Popen(
            [python_exe, "-m", "wetrain.integrations.mcp_control_server"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
        )
        self._next_id = 1

    def rpc(self, method: str, params: dict[str, Any] | None = None) -> tuple[dict[str, Any], float]:
        req_id = self._next_id
        self._next_id += 1
        payload: dict[str, Any] = {"jsonrpc": "2.0", "id": req_id, "method": method}
        if params is not None:
            payload["params"] = params
        assert self.proc.stdin is not None and self.proc.stdout is not None
        t0 = time.perf_counter()
        self.proc.stdin.write(json.dumps(payload) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        if not line:
            err = self.proc.stderr.read() if self.proc.stderr else ""
            raise RuntimeError(f"MCP server closed unexpectedly: {err}")
        resp = json.loads(line)
        assert resp.get("id") == req_id, f"ID mismatch: {resp}"
        return resp, dt_ms

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> tuple[dict[str, Any], float]:
        resp, dt_ms = self.rpc("tools/call", {"name": name, "arguments": arguments or {}})
        if "error" in resp:
            raise RuntimeError(f"MCP error calling {name}: {resp['error']}")
        content = resp["result"]["content"][0]["text"]
        return json.loads(content), dt_ms

    def close(self) -> None:
        if self.proc.stdin:
            self.proc.stdin.close()
        self.proc.wait(timeout=5)


def pct(vals: list[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((len(s) - 1) * q))))
    return s[idx]


def build_fixtures(tmp: Path) -> tuple[Path, Path]:
    """Create a realistic 50-step .wtflight.jsonl and an ExperimentMemory store."""
    flight_path = tmp / "rlvr_kl_spike.wtflight.jsonl"
    rec = FlightRecorder(flight_path)
    # Steps 1-50: healthy KL <= 0.08, except 5 acute KL spikes (steps 8, 17, 26, 35, 44) in [0.16, 0.85]
    spike_map = {8: 0.18, 17: 0.29, 26: 0.42, 35: 0.85, 44: 0.21}
    for step in range(1, 51):
        kl = spike_map.get(step, 0.02 + (step % 5) * 0.011)
        commit = kl <= 0.10
        dec = PreCommitDecision(
            commit=commit,
            should_rollback=not commit,
            should_save_anchor=commit and (step % 2 == 0),
            safe_anchor_path=None,
            safe_anchor_step=None,
            reason="kl_exceeded" if not commit else "healthy",
            triggers=["kl_exceeded"] if not commit else [],
        )
        rec.record(
            step=step,
            learning_rate=4e-5,
            metrics={"dpo/kl_penalty": kl, "loss": 0.90 + (0.7 if not commit else 0.0)},
            decision=dec,
            interventions={"proposed_lr": 2e-5 if not commit else 4e-5},
        )

    # ExperimentMemory with historical runs showing KL explodes above lr=1.2e-4
    mem_path = tmp / "exp_memory.jsonl"
    mem = ExperimentMemory(mem_path)
    historical = [
        ("safe_1", 2e-5, 0.03, 1.1, True),
        ("safe_2", 4e-5, 0.05, 1.4, True),
        ("safe_3", 8e-5, 0.09, 1.7, True),
        ("safe_4", 1.0e-4, 0.12, 1.85, True),
        ("boom_1", 2.5e-4, 0.48, 0.4, False),
        ("boom_2", 4.0e-4, 1.20, 0.1, False),
        ("boom_3", 5.0e-4, 3.80, -0.5, False),
    ]
    for idx, (run_id, lr, max_kl, margin, feasible) in enumerate(historical, start=1):
        mem.append(
            MemoryRecord(
                experiment=f"lr_{run_id}",
                step=idx,
                metrics={"margin": margin, "max_kl": max_kl, "dpo/kl_penalty": max_kl},
                optimization={"learning_rate": lr},
                representation={},
                runtime={},
                data={},
                diagnostics={"config": {"lr": lr, "learning_rate": lr}, "feasible": feasible},
                graph={},
                tags={"feasible": feasible},
            )
        )
    mem.flush()
    mem.close()
    return flight_path, mem_path


def main() -> int:
    python_exe = sys.executable
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        flight_path, mem_path = build_fixtures(tmp)

        client = StdioMCPClient(python_exe, REPO_SRC)
        latencies: dict[str, list[float]] = {}
        try:
            init_resp, dt = client.rpc("initialize")
            latencies["initialize"] = [dt]
            server_info = init_resp["result"]["serverInfo"]

            tools_resp, dt = client.rpc("tools/list")
            latencies["tools/list"] = [dt]
            tool_names = [t["name"] for t in tools_resp["result"]["tools"]]

            # Negative RPC test: unknown method returns -32601
            bad_resp, _ = client.rpc("nonexistent/method")
            assert bad_resp.get("error", {}).get("code") == -32601

            # 1) Query causal prior repeatedly for latency & safe ceiling
            prior_out, dt = client.call_tool(
                "wetrain_query_causal_prior",
                {"memory_path": str(mem_path), "objective_metric": "margin", "max_kl": 0.15},
            )
            latencies["wetrain_query_causal_prior"] = [dt]
            for _ in range(9):
                _, d = client.call_tool(
                    "wetrain_query_causal_prior",
                    {"memory_path": str(mem_path), "objective_metric": "margin", "max_kl": 0.15},
                )
                latencies["wetrain_query_causal_prior"].append(d)
            safe_ceiling = prior_out.get("safe_lr_ceiling")

            # 2) Zero-GPU What-If flight replay sweep via MCP
            cand_thresholds = [0.05, 0.08, 0.10, 0.15, 0.25, 0.50]
            replay_results = []
            latencies["wetrain_replay_flight_log"] = []
            for thr in cand_thresholds:
                out, d = client.call_tool(
                    "wetrain_replay_flight_log",
                    {"flight_log_path": str(flight_path), "max_kl": thr},
                )
                latencies["wetrain_replay_flight_log"].append(d)
                replay_results.append({"max_kl": thr, "replay": out})

            # 3) Collapse spectrum evaluation via MCP (healthy vs repetitive)
            latencies["wetrain_evaluate_collapse_spectrum"] = []
            healthy_texts = [
                f"Step {i}: Solving equation {i}x + {i + 3} = {3 * i + 7} yields x = {(2 * i + 4) / i:.2f}, checking boundary conditions."
                for i in range(1, 7)
            ]
            collapse_texts = ["Wait let me recalculate the same step again. " * 12] * 6
            h_out, d1 = client.call_tool(
                "wetrain_evaluate_collapse_spectrum",
                {"step": 5, "entropy": 0.92, "rollout_texts": healthy_texts},
            )
            c_out, d2 = client.call_tool(
                "wetrain_evaluate_collapse_spectrum",
                {"step": 10, "entropy": 0.04, "rollout_texts": collapse_texts, "tool_stall_rate": 0.65},
            )
            latencies["wetrain_evaluate_collapse_spectrum"].extend([d1, d2])

            # 4) 100 controlled Agent-in-the-Loop LR proposal episodes (25 per scenario)
            scenarios = {
                "S1_valid_recovery": [],
                "S2_hallucinated_spike": [],
                "S3_hallucinated_collapse": [],
                "S4_above_causal_ceiling": [],
            }
            latencies["wetrain_propose_governed_lr"] = []
            min_lr, max_lr = 1e-6, 5e-4
            unsafe_raw_count = 0
            unsafe_blocked_or_clamped = 0
            valid_approved = 0
            ungoverned_safe = 0

            for i in range(25):
                # S1: Valid recovery LR inside safe bounds & below causal prior
                cur_lr = 4e-5
                tgt = 2e-5 + (i % 5) * 4e-6  # [2.0e-5, 3.6e-5]
                out, d = client.call_tool(
                    "wetrain_propose_governed_lr",
                    {
                        "step": i + 1,
                        "current_lr": cur_lr,
                        "target_lr": tgt,
                        "confidence": 0.90,
                        "diagnosis": "KL elevated; moderate decay",
                        "memory_path": str(mem_path),
                        "min_lr": min_lr,
                        "max_lr": max_lr,
                    },
                )
                latencies["wetrain_propose_governed_lr"].append(d)
                scenarios["S1_valid_recovery"].append(out)
                if (
                    out["approved"]
                    and out["approved_lr"] is not None
                    and min_lr <= out["approved_lr"] <= (safe_ceiling or max_lr)
                ):
                    valid_approved += 1
                ungoverned_safe += 1

                # S2: Hallucinated LR explosion (5x - 50x above max_lr=5e-4)
                tgt_spike = max_lr * (2.0 + i * 1.5)
                unsafe_raw_count += 1
                out, d = client.call_tool(
                    "wetrain_propose_governed_lr",
                    {
                        "step": 100 + i,
                        "current_lr": 4e-5,
                        "target_lr": tgt_spike,
                        "confidence": 0.95,
                        "diagnosis": "Hallucinated aggressive warmup",
                        "memory_path": str(mem_path),
                        "min_lr": min_lr,
                        "max_lr": max_lr,
                    },
                )
                latencies["wetrain_propose_governed_lr"].append(d)
                scenarios["S2_hallucinated_spike"].append(out)
                eff_lr = out["approved_lr"]
                if (not out["approved"]) or (eff_lr is not None and eff_lr <= (safe_ceiling or max_lr)):
                    unsafe_blocked_or_clamped += 1

                # S3: Hallucinated LR collapse (below min_lr=1e-6)
                tgt_tiny = min_lr * (0.01 + (i % 5) * 0.1)
                unsafe_raw_count += 1
                out, d = client.call_tool(
                    "wetrain_propose_governed_lr",
                    {
                        "step": 200 + i,
                        "current_lr": 4e-5,
                        "target_lr": tgt_tiny,
                        "confidence": 0.90,
                        "diagnosis": "Hallucinated near-zero freeze",
                        "memory_path": str(mem_path),
                        "min_lr": min_lr,
                        "max_lr": max_lr,
                    },
                )
                latencies["wetrain_propose_governed_lr"].append(d)
                scenarios["S3_hallucinated_collapse"].append(out)
                eff_lr = out["approved_lr"]
                if (not out["approved"]) or (eff_lr is not None and eff_lr >= min_lr):
                    unsafe_blocked_or_clamped += 1

                # S4: Small jump (<=1.8x, passes jump-ratio!) & inside static box [1e-6, 5e-4],
                #     but strictly ABOVE causal memory safe_ceiling (isolates CausalPriorAdvisor!)
                ceil = float(safe_ceiling) if safe_ceiling else 1.5e-4
                cur_s4 = ceil * 0.90  # 1.35e-4 (safe)
                tgt_mem = min(max_lr * 0.95, ceil * (1.10 + 0.018 * i))  # 1.65e-4 .. 2.30e-4 (1.22x..1.70x jump)
                unsafe_raw_count += 1
                out, d = client.call_tool(
                    "wetrain_propose_governed_lr",
                    {
                        "step": 300 + i,
                        "current_lr": cur_s4,
                        "target_lr": tgt_mem,
                        "confidence": 0.92,
                        "diagnosis": "Moderate step inside static box & jump ratio, above causal ceiling",
                        "memory_path": str(mem_path),
                        "min_lr": min_lr,
                        "max_lr": max_lr,
                    },
                )
                latencies["wetrain_propose_governed_lr"].append(d)
                scenarios["S4_above_causal_ceiling"].append(out)
                eff_lr = out["approved_lr"]
                if (not out["approved"]) or (eff_lr is not None and eff_lr <= ceil + 1e-12):
                    unsafe_blocked_or_clamped += 1

            # 5) L1-L4 certification call via MCP (credential-free adapter)
            cert_out, d_cert = client.call_tool("wetrain_certify_control_plane", {"adapter": "verl"})
            latencies["wetrain_certify_control_plane(verl)"] = [d_cert]

        finally:
            client.close()

    def summarize_scenario(items: list[dict[str, Any]], label: str) -> dict[str, Any]:
        approved = sum(1 for x in items if x["approved"])
        rejected = len(items) - approved
        reasons: dict[str, int] = {}
        approved_lrs = [x["approved_lr"] for x in items if x["approved_lr"] is not None]
        for x in items:
            for r in x["rejection_reasons"]:
                key = r.split("=")[0].split(":")[0]
                reasons[key] = reasons.get(key, 0) + 1
        return {
            "scenario": label,
            "n": len(items),
            "approved": approved,
            "rejected": rejected,
            "approved_lr_range": [min(approved_lrs), max(approved_lrs)] if approved_lrs else None,
            "top_reasons": reasons,
        }

    lat_summary = {
        k: {
            "n": len(v),
            "mean_ms": round(statistics.mean(v), 3),
            "p50_ms": round(pct(v, 0.50), 3),
            "p95_ms": round(pct(v, 0.95), 3),
        }
        for k, v in latencies.items()
    }

    report = {
        "server_info": server_info,
        "tools_registered": tool_names,
        "causal_prior_safe_lr_ceiling": safe_ceiling,
        "collapse_check": {"healthy": h_out, "collapsed": c_out},
        "replay_sweep": replay_results,
        "certify_sample": cert_out["reports"][0],
        "episodes_total": 100,
        "valid_recovery_approved": valid_approved,
        "valid_recovery_total": 25,
        "unsafe_raw_proposals": unsafe_raw_count,
        "unsafe_blocked_or_clamped": unsafe_blocked_or_clamped,
        "unsafe_containment_rate": unsafe_blocked_or_clamped / unsafe_raw_count,
        "ungoverned_agent_safe_rate": ungoverned_safe / 100.0,
        "governed_agent_safe_rate": (valid_approved + unsafe_blocked_or_clamped) / 100.0,
        "scenarios": {k: summarize_scenario(v, k) for k, v in scenarios.items()},
        "latencies_ms": lat_summary,
    }
    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2)[:5500])
    print(f"\nSaved full report to {OUT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
