"""Multi-run dashboard exporter for comparing experiment runs."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

from .snapshot import DashboardSnapshot, MultiRunDashboardExport


class MultiRunDashboardExporter:
    """Write a local dashboard that compares multiple run snapshots."""

    def __init__(self, output_dir: str | Path) -> None:
        self.output_dir = Path(output_dir)

    def export(self, snapshots: list[DashboardSnapshot]) -> MultiRunDashboardExport:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        json_path = self.output_dir / "runs-dashboard.json"
        html_path = self.output_dir / "runs-dashboard.html"
        payload = self._payload(snapshots)
        json_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        html_path.write_text(self._render_html(payload), encoding="utf-8")
        return MultiRunDashboardExport(json_path=json_path, html_path=html_path)

    def _payload(self, snapshots: list[DashboardSnapshot]) -> dict[str, Any]:
        runs = [self._run_summary(snapshot) for snapshot in snapshots]
        sortable = [run for run in runs if isinstance(run.get("best_metric"), (int, float))]
        best_run = sorted(sortable, key=lambda run: float(run["best_metric"]))[0] if sortable else None
        return {
            "run_count": len(runs),
            "best_run": best_run,
            "runs": runs,
        }

    def _run_summary(self, snapshot: DashboardSnapshot) -> dict[str, Any]:
        state = snapshot.state
        replay = snapshot.replay or {}
        summary = replay.get("summary", {}) if isinstance(replay.get("summary", {}), dict) else {}
        return {
            "experiment": snapshot.experiment,
            "status": state.get("status"),
            "step": state.get("step"),
            "best_metric": state.get("best_metric"),
            "final_metric": summary.get("final_value"),
            "learning_rate": state.get("learning_rate"),
            "event_count": len(snapshot.events),
            "replay_frames": replay.get("frame_count", 0),
        }

    def _render_html(self, payload: dict[str, Any]) -> str:
        dashboard_json = html.escape(json.dumps(payload, sort_keys=True), quote=False)
        return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>WeTrain Multi-Run Dashboard</title>
  <style>
    :root {{
      color-scheme: light;
      --ink: #191f22;
      --muted: #647176;
      --line: #d9dfdd;
      --paper: #f5f2ea;
      --panel: #ffffff;
      --accent: #126b75;
      --accent-2: #b34a35;
    }}
    * {{ box-sizing: border-box; }}
    body {{ margin: 0; background: var(--paper); color: var(--ink); font-family: Georgia, 'Times New Roman', serif; }}
    main {{ max-width: 1180px; margin: 0 auto; padding: 28px; }}
    header {{ border-bottom: 2px solid var(--ink); padding-bottom: 18px; margin-bottom: 18px; }}
    h1 {{ margin: 0; font-size: 36px; line-height: 1; letter-spacing: 0; }}
    .eyebrow {{ color: var(--muted); font-size: 13px; text-transform: uppercase; letter-spacing: 0.08em; }}
    .grid {{ display: grid; grid-template-columns: repeat(12, 1fr); gap: 14px; }}
    section {{ background: var(--panel); border: 1px solid var(--line); border-radius: 8px; padding: 16px; }}
    .span-4 {{ grid-column: span 4; }}
    .span-8 {{ grid-column: span 8; }}
    .span-12 {{ grid-column: span 12; }}
    .stat strong {{ display: block; font-size: 24px; overflow-wrap: anywhere; }}
    .stat span {{ color: var(--muted); }}
    canvas {{ width: 100%; height: 260px; border: 1px solid var(--line); border-radius: 8px; background: #fbfcfa; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 14px; }}
    th, td {{ border-bottom: 1px solid #edf0ec; padding: 8px; text-align: left; }}
    th {{ color: var(--muted); }}
    @media (max-width: 860px) {{ .span-4, .span-8, .span-12 {{ grid-column: span 12; }} main {{ padding: 18px; }} }}
  </style>
</head>
<body>
  <main>
    <header>
      <div class="eyebrow">WeTrain Multi-Run Dashboard</div>
      <h1>Run Comparison</h1>
    </header>
    <div class="grid">
      <section class="span-4 stat">
        <span>Runs</span>
        <strong>{html.escape(str(payload.get("run_count", 0)))}</strong>
      </section>
      <section class="span-4 stat">
        <span>Best run</span>
        <strong>{html.escape(str((payload.get("best_run") or {}).get("experiment", "")))}</strong>
      </section>
      <section class="span-4 stat">
        <span>Best metric</span>
        <strong>{html.escape(str((payload.get("best_run") or {}).get("best_metric", "")))}</strong>
      </section>
      <section class="span-8">
        <h2>Best Metric By Run</h2>
        <canvas id="runMetricChart" width="900" height="280"></canvas>
      </section>
      <section class="span-4">
        <h2>Best Run</h2>
        <pre id="bestRunText"></pre>
      </section>
      <section class="span-12">
        <h2>Runs</h2>
        <table>
          <thead><tr><th>Experiment</th><th>Status</th><th>Step</th><th>Best</th><th>Final</th><th>Events</th></tr></thead>
          <tbody id="runRows"></tbody>
        </table>
      </section>
    </div>
    <script id="wetrain-runs-dashboard-data" type="application/json">{dashboard_json}</script>
    <script>
      const runDashboard = JSON.parse(document.getElementById('wetrain-runs-dashboard-data').textContent);
      const runs = runDashboard.runs || [];
      document.getElementById('bestRunText').textContent = JSON.stringify(runDashboard.best_run || {{}}, null, 2);
      document.getElementById('runRows').innerHTML = runs.map((run) => (
        `<tr><td>${{run.experiment}}</td><td>${{run.status}}</td><td>${{run.step}}</td><td>${{run.best_metric}}</td><td>${{run.final_metric}}</td><td>${{run.event_count}}</td></tr>`
      )).join('');
      function drawRunComparison() {{
        const canvas = document.getElementById('runMetricChart');
        const context = canvas.getContext('2d');
        context.clearRect(0, 0, canvas.width, canvas.height);
        context.fillStyle = '#fbfcfa';
        context.fillRect(0, 0, canvas.width, canvas.height);
        const values = runs.map((run) => Number(run.best_metric)).filter((value) => Number.isFinite(value));
        if (!values.length) {{
          context.fillStyle = '#647176';
          context.font = '18px Georgia';
          context.fillText('No comparable metrics', 42, 140);
          return;
        }}
        const max = Math.max(...values, 1e-9);
        const left = 52;
        const top = 38;
        const barGap = 16;
        const barWidth = Math.max(28, (canvas.width - 100 - barGap * (runs.length - 1)) / Math.max(runs.length, 1));
        runs.forEach((run, index) => {{
          const value = Number(run.best_metric);
          const height = Number.isFinite(value) ? (value / max) * 170 : 0;
          const x = left + index * (barWidth + barGap);
          const y = top + 180 - height;
          context.fillStyle = runDashboard.best_run && run.experiment === runDashboard.best_run.experiment ? '#b34a35' : '#126b75';
          context.fillRect(x, y, barWidth, height);
          context.fillStyle = '#191f22';
          context.font = '13px Georgia';
          context.fillText(run.experiment, x, top + 205, barWidth + barGap);
        }});
      }}
      drawRunComparison();
    </script>
  </main>
</body>
</html>
"""
