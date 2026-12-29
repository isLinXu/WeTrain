"""Unit & regression tests for Tightening Batch 1:
- BaseRLControlAdapter consolidation
- Zero-dependency single-file HTML/SVG What-If Replay export
- Unified Control-Plane CLI (`certify`, `replay`, `doctor`)
- Control-plane `observe_step` latency budget guard (< 2.0 ms/step)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from wetrain.governance import FlightRecorder, FlightReplayer, PreCommitGatePolicy
from wetrain.governance.control_cli import main as control_cli_main
from wetrain.governance.control_cli import run_doctor


def test_flight_replay_exports_self_contained_html_with_inline_svg(tmp_path: Path) -> None:
    log_path = tmp_path / "run_spike.wtflight.jsonl"
    rec = FlightRecorder(log_path)
    rec.record(step=1, learning_rate=1e-4, metrics={"loss": 0.69, "dpo/kl_penalty": 0.01})
    rec.record(step=2, learning_rate=1e-4, metrics={"loss": 0.68, "dpo/kl_penalty": 0.03})
    rec.record(step=3, learning_rate=1e-4, metrics={"loss": 12.0, "dpo/kl_penalty": 4.50})
    rec.record(step=4, learning_rate=1e-4, metrics={"loss": 50.0, "dpo/kl_penalty": 20.0})

    report = FlightReplayer().replay(
        log_path,
        candidate_policy=PreCommitGatePolicy(max_kl=0.10, kl_metric="dpo/kl_penalty"),
    )
    html_out = tmp_path / "replay_report.html"
    written = report.export_html(html_out)
    assert written == html_out and html_out.is_file()
    content = html_out.read_text(encoding="utf-8")
    assert "<!doctype html>" in content
    assert "<svg" in content and "<circle" in content
    assert "WeTrain What-If Flight Replay Report" in content
    assert "kl_exceeded" in content


def test_unified_control_cli_certify_replay_and_doctor(tmp_path: Path, capsys: Any) -> None:
    # 1. certify --adapter all
    rc_cert = control_cli_main(["certify", "--adapter", "all", "--format", "json"])
    assert rc_cert == 0
    cert_payload = json.loads(capsys.readouterr().out)
    assert len(cert_payload) == 19
    assert all(item["passed"] and item["achieved_level"] == "L4" for item in cert_payload)

    # 2. replay with --html-out
    log_path = tmp_path / "cli_replay.wtflight.jsonl"
    rec = FlightRecorder(log_path)
    rec.record(step=1, learning_rate=1e-4, metrics={"loss": 0.7, "dpo/kl_penalty": 0.02})
    rec.record(step=2, learning_rate=1e-4, metrics={"loss": 5.0, "dpo/kl_penalty": 2.5})
    html_out = tmp_path / "cli_report.html"
    rc_rep = control_cli_main(
        [
            "replay",
            str(log_path),
            "--max-kl",
            "0.10",
            "--format",
            "json",
            "--html-out",
            str(html_out),
        ]
    )
    assert rc_rep == 0
    rep_payload = json.loads(capsys.readouterr().out)
    assert rep_payload["candidate_first_reject_step"] == 2
    assert html_out.is_file()

    # 3. doctor (includes 6-framework certification + observe_step latency budget guard)
    rc_doc = control_cli_main(["doctor", "--format", "json"])
    assert rc_doc == 0
    doc_payload = json.loads(capsys.readouterr().out)
    assert doc_payload["all_certified_l4"] is True
    assert doc_payload["within_latency_budget_2ms"] is True
    assert doc_payload["observe_step_avg_ms"] < 2.0


def test_doctor_latency_budget_guard_direct() -> None:
    info = run_doctor()
    assert info["all_certified_l4"] is True
    assert info["observe_step_avg_ms"] < 2.0
