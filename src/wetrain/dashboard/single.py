"""Single-run dashboard exporter with static HTML rendering."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

from .snapshot import DashboardExport, DashboardSnapshot


class DashboardExporter:
    """Write a dashboard snapshot as JSON plus a small static HTML surface."""

    def __init__(self, output_dir: str | Path) -> None:
        self.output_dir = Path(output_dir)

    def export(self, snapshot: DashboardSnapshot) -> DashboardExport:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        json_path = self.output_dir / "dashboard.json"
        html_path = self.output_dir / "dashboard.html"
        payload = snapshot.to_dict()
        json_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        html_path.write_text(self._render_html(payload), encoding="utf-8")
        return DashboardExport(json_path=json_path, html_path=html_path)

    def _render_html(self, payload: dict[str, Any]) -> str:
        state = payload.get("state", {})
        metrics = state.get("metrics", {})
        replay = payload.get("replay") or {}
        search = payload.get("search") or {}
        best_search = search.get("best") or {}
        graph = payload.get("graph", {})
        memory_graph = payload.get("memory_graph") or {}
        dashboard_json = html.escape(json.dumps(payload, sort_keys=True), quote=False)
        return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>WeTrain Dashboard - {html.escape(str(payload.get("experiment", "experiment")))}</title>
  <style>
    :root {{
      color-scheme: light;
      --ink: #17211c;
      --muted: #66736c;
      --line: #d8ddd8;
      --paper: #f7f6ef;
      --panel: #ffffff;
      --accent: #0d7f6f;
      --accent-2: #bb4d2f;
      --wash: #e8f0ec;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      background: linear-gradient(135deg, var(--paper), #edf4f0 52%, #f8eee8);
      color: var(--ink);
      font-family: Georgia, 'Times New Roman', serif;
    }}
    main {{ max-width: 1180px; margin: 0 auto; padding: 28px; }}
    header {{
      display: grid;
      grid-template-columns: minmax(0, 1fr) auto;
      gap: 20px;
      align-items: end;
      border-bottom: 2px solid var(--ink);
      padding-bottom: 18px;
      margin-bottom: 22px;
    }}
    h1 {{ font-size: 38px; line-height: 1; margin: 0; letter-spacing: 0; }}
    h2 {{ font-size: 18px; margin: 0 0 12px; letter-spacing: 0; }}
    .eyebrow {{ color: var(--muted); font-size: 13px; text-transform: uppercase; letter-spacing: 0.08em; }}
    .grid {{ display: grid; grid-template-columns: repeat(12, 1fr); gap: 14px; }}
    section {{
      background: color-mix(in srgb, var(--panel) 88%, transparent);
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 16px;
      min-width: 0;
    }}
    .span-3 {{ grid-column: span 3; }}
    .span-4 {{ grid-column: span 4; }}
    .span-5 {{ grid-column: span 5; }}
    .span-7 {{ grid-column: span 7; }}
    .span-8 {{ grid-column: span 8; }}
    .span-12 {{ grid-column: span 12; }}
    .stat {{ display: grid; gap: 8px; min-height: 112px; }}
    .stat strong {{ display: block; font-size: 24px; font-weight: 700; overflow-wrap: anywhere; }}
    .stat span {{ color: var(--muted); font-size: 13px; }}
    .toolbar {{ display: flex; gap: 10px; align-items: center; flex-wrap: wrap; margin-bottom: 12px; }}
    input, select {{
      min-height: 36px;
      border: 1px solid var(--line);
      border-radius: 6px;
      padding: 7px 10px;
      background: #fff;
      color: var(--ink);
      font: 14px Georgia, 'Times New Roman', serif;
    }}
    canvas {{ width: 100%; height: 240px; border: 1px solid var(--line); border-radius: 8px; background: #fbfcfa; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 14px; }}
    th, td {{ border-bottom: 1px solid #edf0ec; padding: 8px; text-align: left; vertical-align: top; }}
    th {{ color: var(--muted); font-weight: 700; }}
    code, pre {{ background: #f2f4f1; border-radius: 6px; }}
    pre {{ padding: 12px; overflow: auto; max-height: 340px; }}
    .pill {{ display: inline-flex; align-items: center; border: 1px solid var(--line); border-radius: 999px; padding: 4px 9px; color: var(--muted); }}
    @media (max-width: 860px) {{
      main {{ padding: 18px; }}
      header {{ grid-template-columns: 1fr; }}
      .span-3, .span-4, .span-5, .span-7, .span-8, .span-12 {{ grid-column: span 12; }}
    }}
  </style>
</head>
<body>
  <main>
    <header>
      <div>
        <div class="eyebrow">WeTrain Dashboard</div>
        <h1>{html.escape(str(payload.get("experiment", "experiment")))}</h1>
      </div>
      <span class="pill">{html.escape(str(state.get("status", "")))}</span>
    </header>
    <div class="grid">
      <section class="span-3 stat">
        <span>Step</span>
        <strong>{html.escape(str(state.get("step", "")))}</strong>
      </section>
      <section class="span-3 stat">
        <span>Best metric</span>
        <strong>{html.escape(str(state.get("best_metric", "")))}</strong>
      </section>
      <section class="span-3 stat">
        <span>Learning rate</span>
        <strong>{html.escape(str(state.get("learning_rate", "")))}</strong>
      </section>
      <section class="span-3 stat">
        <span>Replay frames</span>
        <strong>{html.escape(str(replay.get("frame_count", 0)))}</strong>
      </section>
      <section class="span-8">
        <h2>Metric Series</h2>
        <canvas id="metricChart" width="920" height="260"></canvas>
      </section>
      <section class="span-4">
        <h2>Graph Surface</h2>
        <p><strong>{html.escape(str(len(graph)))}</strong> runtime graph nodes</p>
        <p><strong>{html.escape(str(len(memory_graph.get("nodes", []))))}</strong> memory nodes</p>
        <p><strong>{html.escape(str(len(memory_graph.get("edges", []))))}</strong> memory edges</p>
        <pre>{html.escape(json.dumps(best_search, indent=2, sort_keys=True))}</pre>
      </section>
      <section class="span-12">
        <h2>Events</h2>
        <div class="toolbar">
          <label for="eventKind">Kind</label>
          <select id="eventKind"><option value="">All</option></select>
          <label for="eventSearch">Search</label>
          <input id="eventSearch" type="search" placeholder="filter event text">
        </div>
      <table>
        <thead><tr><th>Step</th><th>Kind</th><th>Message</th></tr></thead>
        <tbody id="eventRows"></tbody>
      </table>
      </section>
      <section class="span-5">
        <h2>Metrics</h2>
        <pre>{html.escape(json.dumps(metrics, indent=2, sort_keys=True))}</pre>
      </section>
      <section class="span-7">
        <h2>Replay Summary</h2>
        <pre>{html.escape(json.dumps(replay.get("summary", {}), indent=2, sort_keys=True))}</pre>
      </section>
    </div>
    <script id="wetrain-dashboard-data" type="application/json">{dashboard_json}</script>
    <script>
      const dashboardData = JSON.parse(document.getElementById('wetrain-dashboard-data').textContent);
      const events = dashboardData.events || [];
      const kindSelect = document.getElementById('eventKind');
      const eventSearch = document.getElementById('eventSearch');
      const eventRows = document.getElementById('eventRows');
      [...new Set(events.map((event) => event.kind).filter(Boolean))].sort().forEach((kind) => {{
        const option = document.createElement('option');
        option.value = kind;
        option.textContent = kind;
        kindSelect.appendChild(option);
      }});
      function renderEvents() {{
        const selectedKind = kindSelect.value;
        const query = eventSearch.value.toLowerCase();
        const filtered = events.filter((event) => {{
          const text = `${{event.step}} ${{event.kind}} ${{event.message}}`.toLowerCase();
          return (!selectedKind || event.kind === selectedKind) && (!query || text.includes(query));
        }}).slice(-80);
        eventRows.innerHTML = filtered.map((event) => (
          `<tr><td>${{event.step}}</td><td>${{event.kind}}</td><td>${{event.message}}</td></tr>`
        )).join('');
      }}
      function drawMetricSeries() {{
        const canvas = document.getElementById('metricChart');
        const context = canvas.getContext('2d');
        const seriesByMetric = (dashboardData.replay && dashboardData.replay.metric_series) || {{}};
        const metricName = Object.keys(seriesByMetric)[0];
        const series = metricName ? seriesByMetric[metricName] : [];
        context.clearRect(0, 0, canvas.width, canvas.height);
        context.fillStyle = '#fbfcfa';
        context.fillRect(0, 0, canvas.width, canvas.height);
        context.strokeStyle = '#d8ddd8';
        context.lineWidth = 1;
        for (let index = 0; index < 5; index += 1) {{
          const y = 28 + index * 46;
          context.beginPath();
          context.moveTo(42, y);
          context.lineTo(canvas.width - 24, y);
          context.stroke();
        }}
        context.fillStyle = '#66736c';
        context.font = '18px Georgia';
        context.fillText(metricName || 'metric', 42, 24);
        if (!series.length) {{
          context.fillText('No metric series available', 42, 132);
          return;
        }}
        const values = series.map((item) => Number(item[1]));
        const min = Math.min(...values);
        const max = Math.max(...values);
        const span = Math.max(max - min, 1e-9);
        const left = 46;
        const right = canvas.width - 28;
        const top = 42;
        const bottom = canvas.height - 34;
        context.strokeStyle = '#0d7f6f';
        context.lineWidth = 3;
        context.beginPath();
        series.forEach((item, index) => {{
          const x = left + (series.length === 1 ? 0 : index * (right - left) / (series.length - 1));
          const y = bottom - ((Number(item[1]) - min) / span) * (bottom - top);
          if (index === 0) context.moveTo(x, y);
          else context.lineTo(x, y);
        }});
        context.stroke();
        context.fillStyle = '#bb4d2f';
        series.forEach((item, index) => {{
          const x = left + (series.length === 1 ? 0 : index * (right - left) / (series.length - 1));
          const y = bottom - ((Number(item[1]) - min) / span) * (bottom - top);
          context.beginPath();
          context.arc(x, y, 4, 0, Math.PI * 2);
          context.fill();
        }});
      }}
      kindSelect.addEventListener('change', renderEvents);
      eventSearch.addEventListener('input', renderEvents);
      renderEvents();
      drawMetricSeries();
    </script>
  </main>
</body>
</html>
"""
