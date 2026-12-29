"""MCP-Native Governed Training Control Server (JSON-RPC 2.0 over stdio).

Exposes WeTrain's control-plane primitives as standard Model Context Protocol
(MCP) tools so any external AI coding/ops agent can inspect training health,
replay flight logs, query causal memory priors, and submit **strictly governed**
LR proposals — without ever bypassing WeTrain's symbolic verification guardrails.

Run directly over stdio::

    PYTHONPATH=src python -m wetrain.integrations.mcp_control_server
"""

from __future__ import annotations

import json
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from wetrain.agents.collapse_monitor import CollapseSpectralMonitor
from wetrain.agents.neuro_symbolic import (
    AdvisorProposal,
    AsyncNeuroSymbolicAdvisor,
    SymbolicGatePolicy,
)
from wetrain.governance.certification import ControlPlaneCertifier
from wetrain.governance.flight_recorder import FlightReplayer
from wetrain.governance.pre_commit_gate import PreCommitGatePolicy
from wetrain.memory import ExperimentMemory
from wetrain.memory.causal_prior import CausalPriorAdvisor

MCP_PROTOCOL_VERSION = "2024-11-05"
SERVER_NAME = "wetrain-control-plane"
SERVER_VERSION = "0.2.0"

TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "name": "wetrain_certify_control_plane",
        "description": "Run standardized L1-L4 control-plane certification on all supported framework adapters.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "adapter": {
                    "type": "string",
                    "enum": [
                        "pytrio",
                        "verl",
                        "trl",
                        "openrlhf",
                        "torchtune",
                        "megatron",
                        "torchtitan",
                        "deepspeed",
                        "mlx_lm",
                        "diffusers",
                        "lerobot",
                        "areal",
                        "axolotl",
                        "accelerate",
                        "ray_train",
                        "slime",
                        "tunix",
                        "twinkle",
                        "foreign",
                        "all",
                    ],
                    "default": "all",
                },
            },
        },
    },
    {
        "name": "wetrain_replay_flight_log",
        "description": "Zero-GPU What-If replay of a .wtflight.jsonl log under a candidate PreCommitGatePolicy.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "flight_log_path": {"type": "string"},
                "max_kl": {"type": "number", "default": 0.10},
                "kl_metric": {"type": "string", "default": "dpo/kl_penalty"},
            },
            "required": ["flight_log_path"],
        },
    },
    {
        "name": "wetrain_query_causal_prior",
        "description": "Extract causal safe LR ceiling and pruned shadow-fork candidates from ExperimentMemory.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "memory_path": {"type": "string"},
                "objective_metric": {"type": "string", "default": "margin"},
                "max_kl": {"type": "number", "default": 0.15},
            },
            "required": ["memory_path"],
        },
    },
    {
        "name": "wetrain_evaluate_collapse_spectrum",
        "description": "Run zero-GPU spectral early-warning check for entropy collapse, CoT repetition, or tool stalls.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "step": {"type": "integer", "default": 1},
                "entropy": {"type": "number"},
                "rollout_texts": {"type": "array", "items": {"type": "string"}},
                "tool_stall_rate": {"type": "number"},
            },
        },
    },
    {
        "name": "wetrain_propose_governed_lr",
        "description": "Submit an external AI agent LR proposal through WeTrain's deterministic symbolic governance gate.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "step": {"type": "integer"},
                "current_lr": {"type": "number"},
                "target_lr": {"type": "number"},
                "confidence": {"type": "number", "default": 0.85},
                "diagnosis": {"type": "string", "default": "External MCP agent proposal"},
                "memory_path": {"type": "string"},
                "min_lr": {"type": "number", "default": 1e-6},
                "max_lr": {"type": "number", "default": 5e-4},
            },
            "required": ["step", "current_lr", "target_lr"],
        },
    },
]


class WeTrainMCPControlServer:
    """Stateless JSON-RPC 2.0 dispatcher for governed WeTrain MCP tool calls."""

    def __init__(self) -> None:
        self._certifier = ControlPlaneCertifier()
        self._replayer = FlightReplayer()
        self._collapse_monitor = CollapseSpectralMonitor()

    def call_tool(self, name: str, arguments: Mapping[str, Any] | None = None) -> dict[str, Any]:
        args = dict(arguments or {})
        if name == "wetrain_certify_control_plane":
            adapter = str(args.get("adapter", "all"))
            dispatch = {
                "pytrio": self._certifier.certify_pytrio,
                "verl": self._certifier.certify_verl,
                "trl": self._certifier.certify_trl,
                "openrlhf": self._certifier.certify_openrlhf,
                "torchtune": self._certifier.certify_torchtune,
                "megatron": self._certifier.certify_megatron,
                "torchtitan": self._certifier.certify_torchtitan,
                "deepspeed": self._certifier.certify_deepspeed,
                "mlx_lm": self._certifier.certify_mlx_lm,
                "diffusers": self._certifier.certify_diffusers,
                "lerobot": self._certifier.certify_lerobot,
                "areal": self._certifier.certify_areal,
                "axolotl": self._certifier.certify_axolotl,
                "accelerate": self._certifier.certify_accelerate,
                "ray_train": self._certifier.certify_ray_train,
                "slime": self._certifier.certify_slime,
                "tunix": self._certifier.certify_tunix,
                "twinkle": self._certifier.certify_twinkle,
                "foreign": self._certifier.certify_foreign,
            }
            targets = list(dispatch.keys()) if adapter == "all" else [adapter]
            reports = [dispatch[t]().to_dict() for t in targets]
            return {"reports": reports}

        if name == "wetrain_replay_flight_log":
            path = Path(str(args["flight_log_path"]))
            policy = PreCommitGatePolicy(
                max_kl=float(args.get("max_kl", 0.10)),
                kl_metric=str(args.get("kl_metric", "dpo/kl_penalty")),
            )
            return self._replayer.replay(path, candidate_policy=policy).to_dict()

        if name == "wetrain_query_causal_prior":
            mem = ExperimentMemory(Path(str(args["memory_path"])))
            advisor = CausalPriorAdvisor(
                objective_metric=str(args.get("objective_metric", "margin")),
                max_kl=float(args.get("max_kl", 0.15)),
            )
            return advisor.recommend(mem).to_dict()

        if name == "wetrain_evaluate_collapse_spectrum":
            rep = self._collapse_monitor.observe(
                step=int(args.get("step", 1)),
                entropy=float(args["entropy"]) if args.get("entropy") is not None else None,
                rollout_texts=list(args.get("rollout_texts", [])) or None,
                tool_stall_rate=(
                    float(args["tool_stall_rate"]) if args.get("tool_stall_rate") is not None else None
                ),
            )
            return {
                "step": rep.step,
                "severity": rep.severity,
                "recommended_action": rep.recommended_action,
                "signals": rep.signals,
                "metrics": rep.metrics,
            }

        if name == "wetrain_propose_governed_lr":
            prior = None
            if args.get("memory_path"):
                mem = ExperimentMemory(Path(str(args["memory_path"])))
                prior = CausalPriorAdvisor().recommend(mem)
            gate_policy = SymbolicGatePolicy(
                min_lr=float(args.get("min_lr", 1e-6)),
                max_lr=float(args.get("max_lr", 5e-4)),
            )
            proposal = AdvisorProposal(
                step=int(args["step"]),
                action="adjust_learning_rate",
                confidence=float(args.get("confidence", 0.85)),
                diagnosis=str(args.get("diagnosis", "External MCP agent proposal")),
                target_lr=float(args["target_lr"]),
            )
            with AsyncNeuroSymbolicAdvisor(
                diagnosis_fn=lambda _s, _h, _lr, _p: proposal,
                policy=gate_policy,
            ) as gate:
                gate.submit_telemetry(
                    step=proposal.step,
                    metrics={},
                    current_lr=float(args["current_lr"]),
                    causal_prior=prior,
                )
                verified = gate.poll_verified(wait=True, timeout=2.0)
                audit = gate.audit_log[-1]
            return {
                "approved": verified is not None and verified.verified,
                "approved_lr": verified.clamped_lr if verified is not None else None,
                "rejection_reasons": list(audit.rejection_reasons),
                "causal_safe_lr_ceiling": prior.safe_lr_ceiling if prior is not None else None,
            }

        raise KeyError(f"Unknown MCP tool: {name!r}")

    def handle_jsonrpc(self, request: Mapping[str, Any]) -> dict[str, Any]:
        req_id = request.get("id")
        method = str(request.get("method", ""))
        params = request.get("params") or {}

        try:
            if method == "initialize":
                result: Any = {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
                }
            elif method == "tools/list":
                result = {"tools": TOOL_DEFINITIONS}
            elif method == "tools/call":
                tool_name = str(params["name"])
                tool_args = params.get("arguments") or {}
                payload = self.call_tool(tool_name, tool_args)
                result = {
                    "content": [
                        {"type": "text", "text": json.dumps(payload, ensure_ascii=False)}
                    ]
                }
            else:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32601, "message": f"Method not found: {method}"},
                }
            return {"jsonrpc": "2.0", "id": req_id, "result": result}
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32000, "message": f"{type(exc).__name__}: {exc}"},
            }


def serve_stdio() -> int:
    server = WeTrainMCPControlServer()
    for line in sys.stdin:
        stripped = line.strip()
        if not stripped:
            continue
        req = json.loads(stripped)
        if req.get("id") is None and req.get("method", "").startswith("notifications/"):
            continue
        resp = server.handle_jsonrpc(req)
        sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
        sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(serve_stdio())
