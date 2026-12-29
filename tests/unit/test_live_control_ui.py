"""Real HTTP + SSE integration tests for WeTrain Zero-Dependency Live Control-Plane UI."""

from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from wetrain.governance import (
    AnchorLifecycleManager,
    ControlPlaneEvent,
    FlightRecorder,
    JSONLTelemetrySink,
    LiveControlPlaneServer,
    PreCommitGate,
    PreCommitGatePolicy,
)
from wetrain.governance.live_ui import seed_demo_telemetry


def test_seed_demo_telemetry_populates_dashboard_snapshot(tmp_path: Path) -> None:
    f_log, e_log, a_man = seed_demo_telemetry(tmp_path / "demo")
    server = LiveControlPlaneServer(
        flight_log=f_log,
        events_log=e_log,
        anchors_manifest=a_man,
        host="127.0.0.1",
        port=0,
    )
    snap = server.snapshot()
    assert snap["summary"]["total_steps"] == 10
    assert snap["summary"]["rejected_steps"] == 2
    assert snap["summary"]["rollbacks_triggered"] == 2
    assert snap["latest_budget"] is not None
    assert snap["anchors"] is not None and len(snap["anchors"]["anchors"]) == 3


def test_live_control_plane_ui_http_snapshot_whatif_and_sse_streaming(tmp_path: Path) -> None:
    flight_path = tmp_path / "run.wtflight.jsonl"
    events_path = tmp_path / "events.jsonl"
    anchors_dir = tmp_path / "anchors_meta"

    gate = PreCommitGate(PreCommitGatePolicy(max_kl=0.10, kl_metric="dpo/kl_penalty"))
    anchors = AnchorLifecycleManager(anchors_dir, keep_ping_pong=2, keep_top_k=1, pre_commit_gate=gate)
    ckpt1 = tmp_path / "ckpt_1.pt"
    ckpt1.write_bytes(b"weights-1")
    anchors.register_anchor(step=1, path=ckpt1, metric_name="pass_at_1", metric_value=0.85)

    recorder = FlightRecorder(flight_path)
    recorder.record(step=1, learning_rate=2e-4, metrics={"loss": 0.68, "dpo/kl_penalty": 0.02})
    dec2 = gate.evaluate(step=2, metrics={"loss": 0.65, "dpo/kl_penalty": 0.06})
    recorder.record(step=2, learning_rate=2e-4, metrics={"loss": 0.65, "dpo/kl_penalty": 0.06}, decision=dec2)
    dec3 = gate.evaluate(step=3, metrics={"loss": 14.0, "dpo/kl_penalty": 9.50})
    recorder.record(step=3, learning_rate=1e-4, metrics={"loss": 14.0, "dpo/kl_penalty": 9.50}, decision=dec3)

    ev_sink = JSONLTelemetrySink(events_path)
    ev_sink.emit(
        ControlPlaneEvent(
            event_type="pre_commit_reject",
            step=3,
            severity="critical",
            message="KL spike intercepted before optim_step",
            metrics={"dpo/kl_penalty": 9.50},
        )
    )

    server = LiveControlPlaneServer(
        flight_log=flight_path,
        events_log=events_path,
        anchors_manifest=anchors.manifest_path,
        host="127.0.0.1",
        port=0,
        poll_interval_seconds=0.05,
    )
    base_url = server.start_background()
    try:
        # 1. GET / returns self-contained HTML + inline SVG + EventSource (zero external CDN)
        with urllib.request.urlopen(f"{base_url}/", timeout=5.0) as resp:  # noqa: S310
            html = resp.read().decode("utf-8")
            assert resp.status == 200
            assert "WeTrain Agent-Native Control-Plane Live UI" in html
            assert "EventSource('/api/stream')" in html
            assert "https://cdn" not in html

        # 2. GET /api/snapshot returns complete live state
        with urllib.request.urlopen(f"{base_url}/api/snapshot", timeout=5.0) as resp:  # noqa: S310
            snap = json.loads(resp.read().decode("utf-8"))
            assert snap["summary"]["total_steps"] == 3
            assert snap["summary"]["rejected_steps"] == 1
            assert snap["summary"]["rollbacks_triggered"] == 1
            assert snap["summary"]["risk_metric"] == "dpo/kl_penalty"
            assert len(snap["events"]) == 1
            assert snap["events"][0]["event_type"] == "pre_commit_reject"
            assert snap["anchors"] is not None and len(snap["anchors"]["anchors"]) == 1

        # 3. GET /api/replay runs live Zero-GPU What-If replay with tighter threshold=0.05 -> rejects at step 2 (lead=1)
        with urllib.request.urlopen(  # noqa: S310
            f"{base_url}/api/replay?threshold=0.05&metric=dpo/kl_penalty", timeout=5.0
        ) as resp:
            rep = json.loads(resp.read().decode("utf-8"))
            assert rep["candidate_first_reject_step"] == 2
            assert rep["lead_steps"] == 1

        # 3b. GET /api/health & /api/replay-sweep & 400 validation
        with urllib.request.urlopen(f"{base_url}/api/health", timeout=5.0) as resp:  # noqa: S310
            health = json.loads(resp.read().decode("utf-8"))
            assert health["status"] == "ok"
            assert health["flight_log_exists"] is True
            assert health["total_steps"] == 3

        with urllib.request.urlopen(  # noqa: S310
            f"{base_url}/api/replay-sweep?metric=dpo/kl_penalty&thresholds=0.05,0.20,10.0", timeout=5.0
        ) as resp:
            sweep = json.loads(resp.read().decode("utf-8"))
            assert sweep["metric"] == "dpo/kl_penalty"
            assert len(sweep["results"]) == 3
            assert sweep["results"][0]["threshold"] == 0.05
            assert sweep["results"][0]["candidate_first_reject_step"] == 2

        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(f"{base_url}/api/replay?threshold=notanumber", timeout=5.0)  # noqa: S310
        assert exc_info.value.code == 400
        for query in ("replay?threshold=0", "replay-sweep?thresholds=1,nan", "replay-sweep?thresholds=-1"):
            with pytest.raises(urllib.error.HTTPError) as bad_threshold:
                urllib.request.urlopen(f"{base_url}/api/{query}", timeout=5.0)  # noqa: S310
            assert bad_threshold.value.code == 400

        # 4. GET /api/stream?max_events=2 streams initial snapshot then pushes live update on append
        sse_events: list[dict[str, object]] = []

        def _consume_sse() -> None:
            with urllib.request.urlopen(f"{base_url}/api/stream?max_events=2", timeout=5.0) as resp:  # noqa: S310
                for raw_line in resp:
                    line = raw_line.decode("utf-8").strip()
                    if line.startswith("data: "):
                        sse_events.append(json.loads(line[6:]))

        t = threading.Thread(target=_consume_sse, daemon=True)
        t.start()
        time.sleep(0.15)
        recorder.record(step=4, learning_rate=1e-4, metrics={"loss": 0.61, "dpo/kl_penalty": 0.03})
        t.join(timeout=5.0)

        assert len(sse_events) == 2
        assert sse_events[0]["summary"]["total_steps"] == 3  # type: ignore[index]
        assert sse_events[1]["summary"]["total_steps"] == 4  # type: ignore[index]
    finally:
        server.stop()
