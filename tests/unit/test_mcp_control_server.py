"""Unit tests for WeTrain MCP-Native Governed Training Control Server."""

from __future__ import annotations

import json
from pathlib import Path

from wetrain.governance import FlightRecorder
from wetrain.integrations.mcp_control_server import WeTrainMCPControlServer
from wetrain.memory import ExperimentMemory
from wetrain.orchestration.shadow_fork import ShadowBranchSpec, ShadowForkOrchestrator


def test_mcp_jsonrpc_handshake_and_tools_list() -> None:
    srv = WeTrainMCPControlServer()
    init_resp = srv.handle_jsonrpc({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
    assert init_resp["result"]["serverInfo"]["name"] == "wetrain-control-plane"

    list_resp = srv.handle_jsonrpc({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    tool_names = {t["name"] for t in list_resp["result"]["tools"]}
    assert tool_names == {
        "wetrain_certify_control_plane",
        "wetrain_replay_flight_log",
        "wetrain_query_causal_prior",
        "wetrain_evaluate_collapse_spectrum",
        "wetrain_propose_governed_lr",
    }


def test_mcp_tools_end_to_end_and_governed_lr_enforcement(tmp_path: Path) -> None:
    srv = WeTrainMCPControlServer()

    # 1. Certify via JSON-RPC.
    cert_resp = srv.handle_jsonrpc(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "wetrain_certify_control_plane", "arguments": {"adapter": "pytrio"}},
        }
    )
    cert_payload = json.loads(cert_resp["result"]["content"][0]["text"])
    assert cert_payload["reports"][0]["passed"] is True
    assert cert_payload["reports"][0]["achieved_level"] == "L4"

    # 2. Replay flight log via MCP.
    flight_path = tmp_path / "mcp.wtflight.jsonl"
    rec = FlightRecorder(flight_path)
    rec.record(step=1, learning_rate=1e-4, metrics={"loss": 0.7, "dpo/kl_penalty": 0.02})
    rec.record(step=2, learning_rate=1e-4, metrics={"loss": 5.0, "dpo/kl_penalty": 4.0})
    replay_out = srv.call_tool(
        "wetrain_replay_flight_log",
        {"flight_log_path": str(flight_path), "max_kl": 0.10},
    )
    assert replay_out["candidate_first_reject_step"] == 2

    # 3. Seed causal memory with failed lr=5e-5 -> causal ceiling = 3e-5.
    mem_path = tmp_path / "mcp_mem.jsonl"
    mem = ExperimentMemory(mem_path)
    ShadowForkOrchestrator(
        objective_metric="margin",
        constraints={"kl_penalty": ("<=", 0.15)},
        memory=mem,
    ).run(
        anchor_path="trio://a",
        branches=[
            ShadowBranchSpec("bad_5e-5", {"lr": 5e-5}),
            ShadowBranchSpec("good_1e-5", {"lr": 1e-5}),
        ],
        branch_runner=lambda _a, s: {
            "metrics": {
                "margin": 0.10 if s.config["lr"] == 5e-5 else 0.05,
                "kl_penalty": 0.40 if s.config["lr"] == 5e-5 else 0.05,
            }
        },
    )

    prior_out = srv.call_tool("wetrain_query_causal_prior", {"memory_path": str(mem_path)})
    assert abs(prior_out["safe_lr_ceiling"] - 3e-5) < 1e-12

    # 4. External agent proposes unsafe LR (8e-5 > 3e-5 ceiling) -> REJECTED!
    denied = srv.call_tool(
        "wetrain_propose_governed_lr",
        {
            "step": 3,
            "current_lr": 2e-5,
            "target_lr": 8e-5,
            "memory_path": str(mem_path),
        },
    )
    assert denied["approved"] is False
    assert any("lr_out_of_bounds" in r for r in denied["rejection_reasons"])

    # 5. External agent proposes safe LR (1.5e-5 <= 3e-5 ceiling) -> APPROVED!
    approved = srv.call_tool(
        "wetrain_propose_governed_lr",
        {
            "step": 3,
            "current_lr": 2e-5,
            "target_lr": 1.5e-5,
            "memory_path": str(mem_path),
        },
    )
    assert approved["approved"] is True
    assert abs(approved["approved_lr"] - 1.5e-5) < 1e-12

    # 6. Collapse spectrum check via MCP.
    collapse_out = srv.call_tool(
        "wetrain_evaluate_collapse_spectrum",
        {
            "step": 4,
            "entropy": 0.08,
            "rollout_texts": ["Repeat this exact thought loop forever. " * 25],
        },
    )
    assert collapse_out["severity"] == "critical"
    assert collapse_out["recommended_action"] == "trigger_shadow_fork"
