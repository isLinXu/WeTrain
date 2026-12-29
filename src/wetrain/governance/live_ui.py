"""Zero-Dependency Live Control-Plane Telemetry UI (HTTP + SSE + Interactive What-If).

Serves a self-contained dark-mode operations dashboard using only the Python
standard library (``http.server.ThreadingHTTPServer``, inline SVG, and
Server-Sent Events) — zero npm/React/CDN dependencies, works 100% offline.

Reads live append-only control-plane files:
- ``.wtflight.jsonl`` (:class:`FlightRecorder` step telemetry & gate decisions)
- ``events.jsonl`` (:class:`JSONLTelemetrySink` alerts, rollbacks, collapse & budget events)
- ``anchor_manifest.json`` (:class:`AnchorLifecycleManager` Ping-Pong & Top-K anchors)

Launch via the unified CLI::

    PYTHONPATH=src python -m wetrain.governance.control_cli ui \
      --flight-log run.wtflight.jsonl \
      --events-log events.jsonl \
      --anchors-manifest anchors/anchor_manifest.json \
      --port 8765
"""

from __future__ import annotations

import json
import math
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from wetrain.governance.anchor_lifecycle import AnchorLifecycleManager
from wetrain.governance.flight_recorder import FlightRecorder, FlightReplayer
from wetrain.governance.pre_commit_gate import PreCommitGate, PreCommitGatePolicy
from wetrain.governance.telemetry_alerts import ControlPlaneEvent, JSONLTelemetrySink


def _read_jsonl(path: Path | None, limit: int = 500) -> list[dict[str, Any]]:
    if path is None or not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
                if isinstance(obj, dict):
                    rows.append(obj)
            except json.JSONDecodeError:
                continue
    except OSError:
        return []
    return rows[-limit:]


def _read_json(path: Path | None) -> dict[str, Any] | None:
    if path is None or not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def build_live_snapshot(
    *,
    flight_log: Path | None = None,
    events_log: Path | None = None,
    anchors_manifest: Path | None = None,
) -> dict[str, Any]:
    """Assemble a complete JSON snapshot of current training control-plane state."""
    records = _read_jsonl(flight_log, limit=500)
    events = _read_jsonl(events_log, limit=200)
    anchors = _read_json(anchors_manifest)

    total_steps = len(records)
    rejected = [r for r in records if r.get("committed", r.get("commit", True)) is False]
    rollbacks = [r for r in records if r.get("rolled_back", r.get("should_rollback", False)) is True]
    latest = records[-1] if records else {}

    # Detect primary risk metric key across records
    risk_key = "dpo/kl_penalty"
    for candidate in ("dpo/kl_penalty", "kl", "grad_norm", "actor/kl_loss", "actor/kl"):
        if any(isinstance(r.get("metrics"), dict) and candidate in r["metrics"] for r in records):
            risk_key = candidate
            break

    series: list[dict[str, Any]] = []
    for rec in records:
        raw_metrics = rec.get("metrics")
        metrics: dict[str, Any] = raw_metrics if isinstance(raw_metrics, dict) else {}
        series.append(
            {
                "step": rec.get("step", 0),
                "lr": rec.get("learning_rate"),
                "loss": metrics.get("loss", metrics.get("train_loss")),
                "risk": metrics.get(risk_key),
                "commit": rec.get("committed", rec.get("commit", True)),
                "should_rollback": rec.get("rolled_back", rec.get("should_rollback", False)),
                "reason": rec.get("pre_commit_reason", rec.get("reason", "")),
                "safe_anchor_path": rec.get("anchor_path", rec.get("safe_anchor_path")),
            }
        )

    # Extract latest collapse & budget telemetry from events if present
    latest_collapse = next(
        (e for e in reversed(events) if "collapse" in str(e.get("event_type", "")).lower()),
        None,
    )
    latest_budget = next(
        (e for e in reversed(events) if "budget" in str(e.get("event_type", "")).lower()),
        None,
    )

    return {
        "summary": {
            "total_steps": total_steps,
            "rejected_steps": len(rejected),
            "rollbacks_triggered": len(rollbacks),
            "reject_rate_pct": round((len(rejected) / total_steps * 100.0), 2) if total_steps else 0.0,
            "current_step": latest.get("step", 0),
            "current_lr": latest.get("learning_rate"),
            "active_anchor": latest.get("anchor_path", latest.get("safe_anchor_path")),
            "risk_metric": risk_key,
        },
        "series": series,
        "events": list(reversed(events[-50:])),
        "anchors": anchors,
        "latest_collapse": latest_collapse,
        "latest_budget": latest_budget,
    }


_DASHBOARD_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>WeTrain Control-Plane Live UI</title>
<style>
  :root {
    --bg: #0b0f17; --panel: #121826; --border: #232d42;
    --text: #e6edf7; --muted: #8b9bb4; --accent: #38bdf8;
    --ok: #22c55e; --warn: #f59e0b; --crit: #ef4444;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", "Segoe UI", sans-serif;
         background: var(--bg); color: var(--text); padding: 18px 22px; }
  header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 16px; }
  h1 { font-size: 18px; margin: 0; letter-spacing: 0.3px; }
  .badge { font-size: 12px; padding: 4px 10px; border-radius: 999px; background: #132a20; color: var(--ok); border: 1px solid #1e4d37; }
  .badge.offline { background: #2c1a1a; color: var(--crit); border-color: #5b2525; }
  .kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: 12px; margin-bottom: 16px; }
  .card { background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 12px 14px; }
  .kpi-label { font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.6px; }
  .kpi-val { font-size: 22px; font-weight: 700; margin-top: 4px; font-variant-numeric: tabular-nums; }
  .grid2 { display: grid; grid-template-columns: 2fr 1fr; gap: 14px; margin-bottom: 14px; }
  @media (max-width: 960px) { .grid2 { grid-template-columns: 1fr; } }
  .panel-title { font-size: 13px; font-weight: 600; color: var(--muted); margin: 0 0 10px; display: flex; justify-content: space-between; }
  svg { width: 100%; height: 220px; display: block; background: #0e1420; border-radius: 8px; }
  .events { max-height: 260px; overflow-y: auto; display: flex; flex-direction: column; gap: 8px; }
  .ev { border-left: 3px solid var(--accent); background: #0e1420; padding: 8px 10px; border-radius: 6px; font-size: 12px; }
  .ev.warning { border-left-color: var(--warn); }
  .ev.critical { border-left-color: var(--crit); }
  .ev-head { display: flex; justify-content: space-between; color: var(--muted); font-size: 11px; margin-bottom: 3px; }
  .whatif { display: flex; gap: 10px; align-items: center; flex-wrap: wrap; font-size: 12px; margin-top: 8px; }
  input[type="number"] { background: #0e1420; border: 1px solid var(--border); color: var(--text); border-radius: 6px; padding: 4px 8px; width: 96px; }
  button { background: var(--accent); color: #05131f; border: 0; border-radius: 6px; padding: 5px 12px; font-weight: 600; cursor: pointer; }
  table { width: 100%; border-collapse: collapse; font-size: 12px; }
  th, td { text-align: left; padding: 6px 8px; border-bottom: 1px solid var(--border); }
  th { color: var(--muted); font-weight: 500; }
  .mono { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
</style>
</head>
<body>
<header>
  <h1>WeTrain Agent-Native Control-Plane Live UI</h1>
  <span id="status-badge" class="badge">CONNECTING SSE...</span>
</header>

<section class="kpis">
  <div class="card"><div class="kpi-label">Current Step</div><div id="kpi-step" class="kpi-val">0</div></div>
  <div class="card"><div class="kpi-label">Governed LR</div><div id="kpi-lr" class="kpi-val mono">-</div></div>
  <div class="card"><div class="kpi-label">PreCommit Rejects</div><div id="kpi-rej" class="kpi-val" style="color:var(--warn)">0</div></div>
  <div class="card"><div class="kpi-label">Rollbacks Triggered</div><div id="kpi-rb" class="kpi-val" style="color:var(--crit)">0</div></div>
  <div class="card"><div class="kpi-label">Active Safe Anchor</div><div id="kpi-anc" class="kpi-val mono" style="font-size:13px;word-break:break-all;">-</div></div>
</section>

<section class="grid2">
  <div class="card">
    <div class="panel-title">
      <span>Live Risk &amp; Pre-Commit Interception (<span id="risk-name" class="mono">kl</span>)</span>
      <span style="color:var(--crit)">● Red = Blocked before optim_step</span>
    </div>
    <svg id="risk-svg" viewBox="0 0 640 220"></svg>
    <div class="whatif">
      <label>What-If Threshold:</label>
      <input id="whatif-val" type="number" step="0.05" value="0.10" />
      <button onclick="runWhatIf()">Run Zero-GPU Replay</button>
      <span id="whatif-out" class="mono" style="color:var(--accent)"></span>
    </div>
  </div>
  <div class="card">
    <div class="panel-title"><span>Live Control-Plane Event Stream</span><span id="ev-count">0</span></div>
    <div id="events-list" class="events"></div>
  </div>
</section>

<section class="grid2">
  <div class="card">
    <div class="panel-title"><span>Governed Learning Rate Schedule</span></div>
    <svg id="lr-svg" viewBox="0 0 640 220"></svg>
  </div>
  <div class="card">
    <div class="panel-title"><span>Safe Anchors (Ping-Pong &amp; Top-K)</span></div>
    <table>
      <thead><tr><th>Step</th><th>Role</th><th>Metric</th><th>Status</th></tr></thead>
      <tbody id="anchors-body"><tr><td colspan="4" style="color:var(--muted)">No anchor manifest attached</td></tr></tbody>
    </table>
  </div>
</section>

<script>
let currentRiskMetric = "dpo/kl_penalty";

function renderPolyline(svgId, points, color, markBlocked) {
  const svg = document.getElementById(svgId);
  if (!points.length) { svg.innerHTML = '<text x="20" y="110" fill="#8b9bb4" font-size="13">Waiting for telemetry...</text>'; return; }
  const W = 640, H = 220, pad = 28;
  const vals = points.map(p => p.y).filter(v => typeof v === 'number' && isFinite(v));
  const minY = vals.length ? Math.min(...vals) : 0;
  const maxY = vals.length ? Math.max(...vals) : 1;
  const spanY = Math.max(1e-9, maxY - minY);
  const coords = points.map((p, i) => {
    const x = pad + (points.length === 1 ? (W - 2*pad)/2 : (i / (points.length - 1)) * (W - 2*pad));
    const yVal = (typeof p.y === 'number' && isFinite(p.y)) ? p.y : minY;
    const y = (H - pad) - ((yVal - minY) / spanY) * (H - 2*pad);
    return {x, y, blocked: p.blocked, step: p.step, val: p.y};
  });
  const path = coords.map(c => `${c.x.toFixed(1)},${c.y.toFixed(1)}`).join(' ');
  let html = `<polyline fill="none" stroke="${color}" stroke-width="2.2" points="${path}" />`;
  for (const c of coords) {
    if (markBlocked && c.blocked) {
      html += `<circle cx="${c.x.toFixed(1)}" cy="${c.y.toFixed(1)}" r="5" fill="#ef4444" stroke="#fff" stroke-width="1.2"><title>Step ${c.step}: BLOCKED (${c.val})</title></circle>`;
    } else {
      html += `<circle cx="${c.x.toFixed(1)}" cy="${c.y.toFixed(1)}" r="2.6" fill="${color}"><title>Step ${c.step}: ${c.val}</title></circle>`;
    }
  }
  html += `<text x="8" y="16" fill="#8b9bb4" font-size="11">max=${maxY.toPrecision(4)}</text>`;
  html += `<text x="8" y="${H-6}" fill="#8b9bb4" font-size="11">min=${minY.toPrecision(4)}</text>`;
  svg.innerHTML = html;
}

function renderSnapshot(snap) {
  const s = snap.summary || {};
  currentRiskMetric = s.risk_metric || "dpo/kl_penalty";
  document.getElementById('risk-name').textContent = currentRiskMetric;
  document.getElementById('kpi-step').textContent = s.current_step ?? 0;
  document.getElementById('kpi-lr').textContent = s.current_lr != null ? Number(s.current_lr).toExponential(2) : '-';
  document.getElementById('kpi-rej').textContent = `${s.rejected_steps ?? 0} (${s.reject_rate_pct ?? 0}%)`;
  document.getElementById('kpi-rb').textContent = s.rollbacks_triggered ?? 0;
  document.getElementById('kpi-anc').textContent = s.active_anchor || '-';

  const series = snap.series || [];
  renderPolyline('risk-svg', series.map(r => ({step: r.step, y: r.risk ?? r.loss ?? 0, blocked: r.commit === false})), '#38bdf8', true);
  renderPolyline('lr-svg', series.map(r => ({step: r.step, y: r.lr ?? 0, blocked: false})), '#22c55e', false);

  const evList = document.getElementById('events-list');
  const events = snap.events || [];
  document.getElementById('ev-count').textContent = `${events.length} events`;
  evList.innerHTML = events.length ? events.map(e => `
    <div class="ev ${e.severity || 'info'}">
      <div class="ev-head"><strong class="mono">${e.event_type}</strong><span>step ${e.step} · ${(e.severity || 'info').toUpperCase()}</span></div>
      <div>${e.message || ''}</div>
    </div>`).join('') : '<div style="color:var(--muted);font-size:12px;">No events emitted yet.</div>';

  const tbody = document.getElementById('anchors-body');
  const anc = snap.anchors && snap.anchors.anchors ? snap.anchors.anchors : [];
  const prot = new Set((snap.anchors && snap.anchors.protected_ids) || []);
  if (anc.length) {
    tbody.innerHTML = anc.slice(-8).reverse().map(a => `
      <tr>
        <td class="mono">${a.step}</td>
        <td>${a.role}</td>
        <td class="mono">${a.metric_value != null ? a.metric_value : '-'}</td>
        <td style="color:${a.deleted ? 'var(--muted)' : (prot.has(a.anchor_id) ? 'var(--ok)' : 'var(--accent)')}">${a.deleted ? 'GCed' : (prot.has(a.anchor_id) ? 'PROTECTED' : 'LIVE')}</td>
      </tr>`).join('');
  }
}

async function runWhatIf() {
  const thr = document.getElementById('whatif-val').value;
  const resp = await fetch(`/api/replay?threshold=${encodeURIComponent(thr)}&metric=${encodeURIComponent(currentRiskMetric)}`);
  const data = await resp.json();
  document.getElementById('whatif-out').textContent =
    data.error ? data.error : `first_reject=step ${data.candidate_first_reject_step}, lead_steps=${data.lead_steps}, saved_updates=${data.prevented_commits}`;
}

function connectSSE() {
  const badge = document.getElementById('status-badge');
  const es = new EventSource('/api/stream');
  es.onopen = () => { badge.textContent = 'LIVE SSE CONNECTED'; badge.className = 'badge'; };
  es.onmessage = (msg) => { renderSnapshot(JSON.parse(msg.data)); };
  es.onerror = () => { badge.textContent = 'RECONNECTING...'; badge.className = 'badge offline'; };
}

fetch('/api/snapshot').then(r => r.json()).then(renderSnapshot);
connectSSE();
</script>
</body>
</html>
"""


class LiveControlPlaneServer:
    """Thread-safe local HTTP + SSE server for WeTrain Live Control-Plane UI."""

    def __init__(
        self,
        *,
        flight_log: Path | None = None,
        events_log: Path | None = None,
        anchors_manifest: Path | None = None,
        host: str = "127.0.0.1",
        port: int = 8765,
        poll_interval_seconds: float = 0.5,
    ) -> None:
        self.flight_log = Path(flight_log) if flight_log is not None else None
        self.events_log = Path(events_log) if events_log is not None else None
        self.anchors_manifest = Path(anchors_manifest) if anchors_manifest is not None else None
        self.host = host
        self.port = int(port)
        self.poll_interval_seconds = max(0.05, float(poll_interval_seconds))
        self._stop_event = threading.Event()
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def snapshot(self) -> dict[str, Any]:
        return build_live_snapshot(
            flight_log=self.flight_log,
            events_log=self.events_log,
            anchors_manifest=self.anchors_manifest,
        )

    def replay_what_if(self, *, threshold: float, metric: str) -> dict[str, Any]:
        if self.flight_log is None or not self.flight_log.is_file():
            return {"error": "No flight log file available for replay"}
        if "grad" in metric.lower():
            policy = PreCommitGatePolicy(max_grad_norm=threshold, grad_norm_metric=metric)
        else:
            policy = PreCommitGatePolicy(max_kl=threshold, kl_metric=metric)
        report = FlightReplayer().replay(self.flight_log, candidate_policy=policy)
        return report.to_dict()

    def _make_handler(self) -> type[BaseHTTPRequestHandler]:
        parent = self

        class _Handler(BaseHTTPRequestHandler):
            def _send_bytes(self, status: int, content_type: str, data: bytes) -> None:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self) -> None:  # noqa: N802
                parsed = urlparse(self.path)
                if parsed.path in {"/", "/index.html"}:
                    self._send_bytes(200, "text/html; charset=utf-8", _DASHBOARD_HTML.encode("utf-8"))
                    return

                if parsed.path == "/api/health":
                    snap = parent.snapshot()
                    body = json.dumps(
                        {
                            "status": "ok",
                            "flight_log_exists": bool(parent.flight_log and parent.flight_log.is_file()),
                            "events_log_exists": bool(parent.events_log and parent.events_log.is_file()),
                            "anchors_manifest_exists": bool(
                                parent.anchors_manifest and parent.anchors_manifest.is_file()
                            ),
                            "total_steps": snap["summary"]["total_steps"],
                        },
                        ensure_ascii=False,
                    ).encode("utf-8")
                    self._send_bytes(200, "application/json; charset=utf-8", body)
                    return

                if parsed.path == "/api/snapshot":
                    body = json.dumps(parent.snapshot(), ensure_ascii=False).encode("utf-8")
                    self._send_bytes(200, "application/json; charset=utf-8", body)
                    return

                if parsed.path == "/api/replay":
                    qs = parse_qs(parsed.query)
                    try:
                        threshold = float(qs.get("threshold", ["0.10"])[0])
                        if not math.isfinite(threshold) or threshold <= 0:
                            raise ValueError("expected a finite positive threshold")
                    except ValueError:
                        self._send_bytes(
                            400,
                            "application/json; charset=utf-8",
                            b'{"error":"invalid_threshold"}',
                        )
                        return
                    metric = str(qs.get("metric", ["dpo/kl_penalty"])[0])
                    res = parent.replay_what_if(threshold=threshold, metric=metric)
                    body = json.dumps(res, ensure_ascii=False).encode("utf-8")
                    self._send_bytes(200, "application/json; charset=utf-8", body)
                    return

                if parsed.path == "/api/replay-sweep":
                    qs = parse_qs(parsed.query)
                    metric = str(qs.get("metric", ["dpo/kl_penalty"])[0])
                    raw_list = str(qs.get("thresholds", ["0.05,0.10,0.20"])[0])
                    try:
                        thresholds = [float(x.strip()) for x in raw_list.split(",") if x.strip()]
                        if not thresholds or any(not math.isfinite(t) or t <= 0 for t in thresholds):
                            raise ValueError("expected finite positive thresholds")
                    except ValueError:
                        self._send_bytes(
                            400,
                            "application/json; charset=utf-8",
                            b'{"error":"invalid_thresholds"}',
                        )
                        return
                    results = [
                        {"threshold": t, **parent.replay_what_if(threshold=t, metric=metric)}
                        for t in thresholds
                    ]
                    body = json.dumps({"metric": metric, "results": results}, ensure_ascii=False).encode("utf-8")
                    self._send_bytes(200, "application/json; charset=utf-8", body)
                    return

                if parsed.path == "/api/stream":
                    qs = parse_qs(parsed.query)
                    max_events = int(qs.get("max_events", ["0"])[0])
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close" if max_events > 0 else "keep-alive")
                    self.end_headers()
                    if max_events > 0:
                        self.close_connection = True

                    last_payload: str | None = None
                    sent = 0
                    try:
                        while not parent._stop_event.is_set():
                            payload = json.dumps(parent.snapshot(), ensure_ascii=False)
                            if payload != last_payload:
                                self.wfile.write(f"data: {payload}\n\n".encode())
                                self.wfile.flush()
                                last_payload = payload
                                sent += 1
                                if max_events > 0 and sent >= max_events:
                                    break
                            time.sleep(parent.poll_interval_seconds)
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        pass
                    return

                self._send_bytes(404, "application/json; charset=utf-8", b'{"error":"not_found"}')

            def log_message(self, format: str, *args: Any) -> None:
                del format, args

        return _Handler

    def start_background(self) -> str:
        """Start the server in a daemon thread and return its base URL."""
        self._stop_event.clear()
        self._httpd = ThreadingHTTPServer((self.host, self.port), self._make_handler())
        bound_port = self._httpd.server_address[1]
        self.port = int(bound_port)
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        return f"http://{self.host}:{self.port}"

    def stop(self) -> None:
        self._stop_event.set()
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None

    def serve_forever(self) -> int:
        url = self.start_background()
        print(f"WeTrain Control-Plane Live UI running at {url} (Ctrl+C to stop)")
        try:
            while not self._stop_event.is_set():
                time.sleep(0.25)
        except KeyboardInterrupt:
            pass
        finally:
            self.stop()
        return 0


def seed_demo_telemetry(demo_dir: Path) -> tuple[Path, Path, Path]:
    """Generate a realistic 10-step control-plane demo workspace for ``ui --demo``."""
    demo_dir = Path(demo_dir)
    demo_dir.mkdir(parents=True, exist_ok=True)
    flight_path = demo_dir / "demo.wtflight.jsonl"
    events_path = demo_dir / "events.jsonl"
    anchors_dir = demo_dir / "anchors_meta"

    gate = PreCommitGate(PreCommitGatePolicy(max_kl=0.10, kl_metric="dpo/kl_penalty"))
    anchors = AnchorLifecycleManager(anchors_dir, keep_ping_pong=2, keep_top_k=1, pre_commit_gate=gate)
    recorder = FlightRecorder(flight_path)
    sink = JSONLTelemetrySink(events_path)

    trace = [
        (1, 2e-4, 0.72, 0.015, 0.62),
        (2, 2e-4, 0.68, 0.028, 0.68),
        (3, 2e-4, 0.64, 0.055, 0.74),
        (4, 2e-4, 18.4, 12.60, 0.22),  # KL spike -> intercepted & rolled back
        (5, 1e-4, 0.62, 0.032, 0.76),
        (6, 1e-4, 0.59, 0.041, 0.81),
        (7, 1e-4, 9.20, 4.800, 0.35),  # 2nd spike -> intercepted & LR halved again
        (8, 5e-5, 0.57, 0.025, 0.84),
        (9, 5e-5, 0.54, 0.021, 0.87),
        (10, 5e-5, 0.52, 0.019, 0.89),
    ]
    for step, lr, loss, kl, score in trace:
        metrics = {"loss": loss, "dpo/kl_penalty": kl, "pass_at_1": score}
        dec = gate.evaluate(step=step, metrics=metrics)
        recorder.record(step=step, learning_rate=lr, metrics=metrics, decision=dec)
        if dec.commit:
            if step in {2, 6, 9}:
                ckpt = demo_dir / f"anchor_step_{step}.pt"
                ckpt.write_bytes(f"demo-lora-weights-step-{step}".encode())
                anchors.register_anchor(step=step, path=ckpt, metric_name="pass_at_1", metric_value=score)
            sink.emit(
                ControlPlaneEvent(
                    event_type="step_committed",
                    step=step,
                    severity="info",
                    message=f"Healthy commit (kl={kl:.3f}, pass@1={score:.2f})",
                    metrics=metrics,
                )
            )
        else:
            sink.emit(
                ControlPlaneEvent(
                    event_type="pre_commit_reject",
                    step=step,
                    severity="critical",
                    message=f"Blocked toxic update before optim_step; restored {dec.safe_anchor_path}",
                    metrics=metrics,
                )
            )

    sink.emit(
        ControlPlaneEvent(
            event_type="budget_throttle",
            step=9,
            severity="warning",
            message="Token budget reached 75% soft ceiling; scaled RLVR group_size by 0.5x",
            metrics={"utilization": 0.78},
        )
    )
    return flight_path, events_path, anchors.manifest_path


__all__ = [
    "LiveControlPlaneServer",
    "build_live_snapshot",
    "seed_demo_telemetry",
]
