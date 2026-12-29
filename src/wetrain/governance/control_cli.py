"""Unified WeTrain Control-Plane CLI (`certify`, `replay`, `mcp-serve`, `doctor`).

Consolidates control-plane operational commands behind one clean interface::

    PYTHONPATH=src python -m wetrain.governance.control_cli certify --adapter all
    PYTHONPATH=src python -m wetrain.governance.control_cli replay run.wtflight.jsonl --max-kl 0.10 --html-out report.html
    PYTHONPATH=src python -m wetrain.governance.control_cli doctor --format json
    PYTHONPATH=src python -m wetrain.governance.control_cli mcp-serve
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import platform
import sys
import tempfile
from math import isfinite
from pathlib import Path
from time import perf_counter
from typing import Any

from wetrain.core.experiment import Experiment
from wetrain.governance.certification import ControlPlaneCertifier
from wetrain.governance.flight_recorder import FlightReplayer
from wetrain.governance.pre_commit_gate import PreCommitGatePolicy
from wetrain.integrations.mcp_control_server import serve_stdio


def _benchmark_observe_step_ms(steps: int = 100) -> float:
    """Measure average control-plane ``observe_step`` latency in milliseconds."""
    with tempfile.TemporaryDirectory(prefix="wetrain_doctor_bench_") as tmp:
        exp = (
            Experiment("doctor-latency", artifact_dir=Path(tmp), enable_checkpoints=False)
            .model("sim-model")
            .optimizer("adamw", learning_rate=1e-4)
            .goal(primary_metric="loss", direction="min", target=0.0, max_steps=steps + 10)
        )
        bridge = exp.bridge()
        # Warm-up 5 steps
        for s in range(1, 6):
            bridge.observe_step(metrics={"loss": 1.0 / s}, step=s)
        t0 = perf_counter()
        for s in range(6, 6 + steps):
            bridge.observe_step(metrics={"loss": 1.0 / s}, step=s)
        elapsed_ms = (perf_counter() - t0) * 1000.0
        bridge.finish()
    return elapsed_ms / max(1, steps)


def run_doctor() -> dict[str, Any]:
    """Inspect environment, optional framework availability, L1-L4 certification, and step latency."""
    optional_pkgs = (
        "torch",
        "transformers",
        "trl",
        "pytrio",
        "verl",
        "openrlhf",
        "torchtune",
        "torchtitan",
        "megatron",
        "deepspeed",
        "mlx",
        "diffusers",
        "lerobot",
        "areal",
        "axolotl",
        "accelerate",
        "ray",
        "swanlab",
    )
    installed = {pkg: (importlib.util.find_spec(pkg) is not None) for pkg in optional_pkgs}

    certifier = ControlPlaneCertifier()
    cert_summary = {
        rep.adapter: {
            "passed": rep.passed,
            "achieved_level": rep.achieved_level,
        }
        for rep in certifier.certify_all()
    }
    avg_step_ms = _benchmark_observe_step_ms(steps=100)
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "optional_packages": installed,
        "certifications": cert_summary,
        "all_certified_l4": all(v["passed"] and v["achieved_level"] == "L4" for v in cert_summary.values()),
        "observe_step_avg_ms": round(avg_step_ms, 4),
        "within_latency_budget_2ms": avg_step_ms < 2.0,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="wetrain-control",
        description="Unified WeTrain Control-Plane CLI (certify, replay, mcp-serve, doctor)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    from wetrain.governance.certification import REGISTERED_ADAPTER_NAMES

    p_cert = sub.add_parser("certify", help="Run L1-L4 control-plane certification.")
    p_cert.add_argument(
        "--adapter",
        choices=(*REGISTERED_ADAPTER_NAMES, "all"),
        default="all",
    )
    p_cert.add_argument("--format", choices=("markdown", "json"), default="markdown")

    p_rep = sub.add_parser("replay", help="Compare decisions on a .wtflight.jsonl log or a CSV (step, metric, optional committed).")
    p_rep.add_argument("flight_log", type=Path, help="WeTrain flight log or CSV with step, selected metrics and optional committed.")
    p_rep.add_argument("--max-kl", type=float, help="KL limit (default 0.10 when no other limit is set).")
    p_rep.add_argument("--kl-metric", help="KL field (CSV: kl, flight log: dpo/kl_penalty).")
    p_rep.add_argument("--max-grad-norm", type=float, help="Veto updates above this gradient norm.")
    p_rep.add_argument("--grad-norm-metric", default="grad_norm", help="Gradient norm field (default: grad_norm).")
    p_rep.add_argument("--format", choices=("markdown", "json"), default="markdown")
    p_rep.add_argument("--html-out", type=Path, default=None)

    p_doc = sub.add_parser("doctor", help="Diagnose environment, L1-L4 certifications, and latency.")
    p_doc.add_argument("--format", choices=("markdown", "json"), default="json")

    sub.add_parser("mcp-serve", help="Start JSON-RPC 2.0 stdio MCP Control Server.")

    p_ui = sub.add_parser("ui", help="Launch zero-dependency Live Control-Plane HTTP/SSE Dashboard.")
    p_ui.add_argument("--flight-log", type=Path, default=None, help="Path to .wtflight.jsonl log.")
    p_ui.add_argument("--events-log", type=Path, default=None, help="Path to JSONLTelemetrySink events.jsonl.")
    p_ui.add_argument("--anchors-manifest", type=Path, default=None, help="Path to anchor_manifest.json.")
    p_ui.add_argument("--demo", action="store_true", help="Seed a 10-step demo run so the dashboard opens populated.")
    p_ui.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    p_ui.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765).")
    p_ui.add_argument("--poll-interval", type=float, default=0.5, help="SSE poll interval in seconds.")

    args = parser.parse_args(argv)

    if args.command == "certify":
        from wetrain.governance.certification import main as cert_main

        return cert_main(["--adapter", args.adapter, "--format", args.format])

    if args.command == "replay":
        path = args.flight_log
        if not path.is_file():
            parser.error(f"Replay input is not a file: {path}")
        if args.html_out and args.html_out.exists() and path.samefile(args.html_out):
            parser.error("--html-out must differ from the input file")
        max_kl = args.max_kl
        if max_kl is None and args.max_grad_norm is None:
            max_kl = 0.10
        if any(v is not None and (not isfinite(v) or v <= 0) for v in (max_kl, args.max_grad_norm)):
            parser.error("Replay thresholds must be finite and positive")
        policy = PreCommitGatePolicy(
            max_kl=max_kl,
            kl_metric=args.kl_metric or ("kl" if path.suffix.lower() == ".csv" else "dpo/kl_penalty"),
            max_grad_norm=args.max_grad_norm,
            grad_norm_metric=args.grad_norm_metric,
        )
        try:
            report = FlightReplayer().replay(path, candidate_policy=policy, require_metrics=True)
            if not report.total_steps:
                parser.error(f"No replay records in {path}")
            if args.html_out is not None:
                report.export_html(args.html_out)
        except (OSError, ValueError, KeyError, TypeError, AttributeError, csv.Error) as exc:
            parser.error(f"Cannot replay {path}: {exc}")
        if args.format == "json":
            print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
        else:
            print(report.to_markdown())
        return 0

    if args.command == "doctor":
        info = run_doctor()
        if args.format == "json":
            print(json.dumps(info, indent=2, ensure_ascii=False))
        else:
            lines = [
                "# WeTrain Control-Plane Doctor",
                f"- **Python**: `{info['python']}`",
                f"- **All {len(info['certifications'])} Frameworks L4 Certified**: `{info['all_certified_l4']}`",
                f"- **Control-Plane `observe_step` Avg Latency**: `{info['observe_step_avg_ms']:.4f} ms/step`",
            ]
            print("\n".join(lines))
        return 0 if info["all_certified_l4"] else 1

    if args.command == "mcp-serve":
        return serve_stdio()

    if args.command == "ui":
        from wetrain.governance.live_ui import LiveControlPlaneServer, seed_demo_telemetry

        if args.demo:
            with tempfile.TemporaryDirectory(prefix="wetrain_ui_demo_") as demo_tmp:
                f_log, e_log, a_man = seed_demo_telemetry(Path(demo_tmp))
                server = LiveControlPlaneServer(
                    flight_log=f_log,
                    events_log=e_log,
                    anchors_manifest=a_man,
                    host=args.host,
                    port=args.port,
                    poll_interval_seconds=args.poll_interval,
                )
                return server.serve_forever()

        server = LiveControlPlaneServer(
            flight_log=args.flight_log,
            events_log=args.events_log,
            anchors_manifest=args.anchors_manifest,
            host=args.host,
            port=args.port,
            poll_interval_seconds=args.poll_interval,
        )
        return server.serve_forever()

    return 2


if __name__ == "__main__":
    sys.exit(main())
