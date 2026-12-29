"""Memory graph dashboard exporter with interactive SVG visualization."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

from ..memory import MemoryGraph
from .snapshot import MemoryGraphDashboardExport


class MemoryGraphDashboardExporter:
    """Write an interactive static dashboard for memory graph inspection."""

    def __init__(self, output_dir: str | Path) -> None:
        self.output_dir = Path(output_dir)

    def export(self, experiment: str, graph: MemoryGraph) -> MemoryGraphDashboardExport:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        json_path = self.output_dir / "memory-graph-dashboard.json"
        html_path = self.output_dir / "memory-graph-dashboard.html"
        payload = self._payload(experiment, graph)
        json_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        html_path.write_text(self._render_html(payload), encoding="utf-8")
        return MemoryGraphDashboardExport(json_path=json_path, html_path=html_path)

    def _payload(self, experiment: str, graph: MemoryGraph) -> dict[str, Any]:
        graph_payload = graph.to_dict()
        kind_counts: dict[str, int] = {}
        relation_counts: dict[str, int] = {}
        for node in graph.nodes:
            kind_counts[node.kind] = kind_counts.get(node.kind, 0) + 1
        for edge in graph.edges:
            relation_counts[edge.relation] = relation_counts.get(edge.relation, 0) + 1
        return {
            "experiment": experiment,
            "graph": graph_payload,
            "node_count": len(graph.nodes),
            "edge_count": len(graph.edges),
            "kind_counts": kind_counts,
            "relation_counts": relation_counts,
        }

    def _render_html(self, payload: dict[str, Any]) -> str:
        dashboard_json = html.escape(json.dumps(payload, sort_keys=True), quote=False)
        experiment = html.escape(str(payload.get("experiment", "experiment")))
        return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>WeTrain Memory Atlas - {experiment}</title>
  <style>
    :root {{
      color-scheme: dark;
      --ink: #f7f1dc;
      --muted: #b6ae93;
      --paper: #11140f;
      --panel: rgba(25, 30, 22, 0.86);
      --line: rgba(247, 241, 220, 0.18);
      --gold: #d9b45f;
      --green: #5fb884;
      --rust: #c86346;
      --blue: #73a8c7;
      --shadow: rgba(0, 0, 0, 0.38);
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      color: var(--ink);
      background:
        radial-gradient(circle at 12% 8%, rgba(217, 180, 95, 0.18), transparent 28rem),
        radial-gradient(circle at 80% 12%, rgba(95, 184, 132, 0.16), transparent 30rem),
        linear-gradient(135deg, #10130d, #171b14 55%, #211711);
      font-family: Palatino, 'Book Antiqua', Georgia, serif;
    }}
    body::before {{
      content: "";
      position: fixed;
      inset: 0;
      pointer-events: none;
      background-image:
        linear-gradient(rgba(247, 241, 220, 0.04) 1px, transparent 1px),
        linear-gradient(90deg, rgba(247, 241, 220, 0.04) 1px, transparent 1px);
      background-size: 34px 34px;
      mask-image: linear-gradient(to bottom, rgba(0,0,0,0.85), transparent);
    }}
    main {{ max-width: 1320px; margin: 0 auto; padding: 30px; position: relative; }}
    header {{
      display: grid;
      grid-template-columns: minmax(0, 1fr) auto;
      gap: 24px;
      align-items: end;
      margin-bottom: 20px;
      border-bottom: 1px solid var(--line);
      padding-bottom: 18px;
    }}
    h1 {{ margin: 0; font-size: clamp(34px, 5vw, 66px); line-height: 0.95; letter-spacing: -0.04em; }}
    h2 {{ margin: 0 0 12px; font-size: 18px; color: var(--gold); font-weight: 600; }}
    .eyebrow {{ color: var(--muted); text-transform: uppercase; letter-spacing: 0.14em; font-size: 12px; }}
    .grid {{ display: grid; grid-template-columns: repeat(12, 1fr); gap: 14px; }}
    section, .stat {{
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 16px;
      box-shadow: 0 18px 46px var(--shadow);
      backdrop-filter: blur(12px);
    }}
    section {{ padding: 16px; }}
    .stat {{ min-width: 150px; padding: 14px 18px; }}
    .stat span {{ color: var(--muted); display: block; font-size: 12px; text-transform: uppercase; letter-spacing: 0.1em; }}
    .stat strong {{ font-size: 30px; display: block; margin-top: 4px; }}
    .span-4 {{ grid-column: span 4; }}
    .span-8 {{ grid-column: span 8; }}
    .span-12 {{ grid-column: span 12; }}
    .toolbar {{ display: flex; gap: 10px; flex-wrap: wrap; align-items: center; margin-bottom: 12px; }}
    input, select {{
      min-height: 38px;
      color: var(--ink);
      background: rgba(247, 241, 220, 0.08);
      border: 1px solid var(--line);
      border-radius: 999px;
      padding: 8px 12px;
      font: 14px Palatino, Georgia, serif;
      outline: none;
    }}
    input::placeholder {{ color: rgba(247, 241, 220, 0.52); }}
    svg {{
      width: 100%;
      min-height: 520px;
      border-radius: 14px;
      border: 1px solid rgba(217, 180, 95, 0.2);
      background:
        radial-gradient(circle at 50% 40%, rgba(217, 180, 95, 0.08), transparent 20rem),
        rgba(6, 8, 5, 0.55);
    }}
    .node {{ cursor: pointer; transition: opacity 160ms ease; }}
    .node circle {{ stroke: rgba(247, 241, 220, 0.72); stroke-width: 1.5; }}
    .node text {{ fill: var(--ink); font-size: 11px; paint-order: stroke; stroke: rgba(10, 12, 8, 0.88); stroke-width: 3px; }}
    .edge {{ stroke: rgba(247, 241, 220, 0.3); stroke-width: 1.2; }}
    .dim {{ opacity: 0.14; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
    th, td {{ border-bottom: 1px solid var(--line); padding: 8px; text-align: left; vertical-align: top; }}
    th {{ color: var(--muted); font-weight: 600; }}
    code, pre {{ background: rgba(247, 241, 220, 0.07); border-radius: 8px; }}
    pre {{ padding: 12px; overflow: auto; max-height: 320px; }}
    .pill {{ display: inline-flex; border: 1px solid var(--line); border-radius: 999px; padding: 4px 9px; color: var(--muted); margin: 3px; }}
    @media (max-width: 900px) {{
      main {{ padding: 18px; }}
      header {{ grid-template-columns: 1fr; }}
      .span-4, .span-8, .span-12 {{ grid-column: span 12; }}
    }}
  </style>
</head>
<body>
  <main>
    <header>
      <div>
        <div class="eyebrow">WeTrain Memory Atlas</div>
        <h1>{experiment}</h1>
      </div>
      <div class="stat">
        <span>Graph size</span>
        <strong>{html.escape(str(payload.get("node_count", 0)))} / {html.escape(str(payload.get("edge_count", 0)))}</strong>
      </div>
    </header>
    <div class="grid">
      <section class="span-8">
        <h2>Runtime Memory Graph</h2>
        <div class="toolbar">
          <input id="graphSearch" type="search" placeholder="search node id, kind, attribute">
          <select id="kindFilter"><option value="">All node kinds</option></select>
          <select id="relationFilter"><option value="">All relations</option></select>
        </div>
        <svg id="graphSvg" viewBox="0 0 980 560" role="img" aria-label="Memory graph visualization"></svg>
      </section>
      <section class="span-4">
        <h2>Selected Node</h2>
        <pre id="selectedNode">Click a node to inspect its attributes.</pre>
        <h2>Node Kinds</h2>
        <div id="kindCounts"></div>
        <h2>Relations</h2>
        <div id="relationCounts"></div>
      </section>
      <section class="span-12">
        <h2>Visible Nodes</h2>
        <table>
          <thead><tr><th>ID</th><th>Kind</th><th>Attributes</th></tr></thead>
          <tbody id="nodeRows"></tbody>
        </table>
      </section>
    </div>
    <script id="wetrain-memory-graph-data" type="application/json">{dashboard_json}</script>
    <script>
      const atlas = JSON.parse(document.getElementById('wetrain-memory-graph-data').textContent);
      const nodes = (atlas.graph && atlas.graph.nodes) || [];
      const edges = (atlas.graph && atlas.graph.edges) || [];
      const kindFilter = document.getElementById('kindFilter');
      const relationFilter = document.getElementById('relationFilter');
      const graphSearch = document.getElementById('graphSearch');
      const selectedNode = document.getElementById('selectedNode');
      const svg = document.getElementById('graphSvg');
      const nodeRows = document.getElementById('nodeRows');
      const palette = ['#d9b45f', '#5fb884', '#c86346', '#73a8c7', '#d08cc0', '#9bca6b'];

      function textOfNode(node) {{
        return `${{node.id}} ${{node.kind}} ${{JSON.stringify(node.attributes || {{}})}}`.toLowerCase();
      }}
      function populateSelect(select, values) {{
        [...new Set(values.filter(Boolean))].sort().forEach((value) => {{
          const option = document.createElement('option');
          option.value = value;
          option.textContent = value;
          select.appendChild(option);
        }});
      }}
      function renderCounts(id, counts) {{
        document.getElementById(id).innerHTML = Object.entries(counts || {{}})
          .sort((a, b) => b[1] - a[1])
          .map(([name, count]) => `<span class="pill">${{name}} · ${{count}}</span>`)
          .join('');
      }}
      function filteredGraph() {{
        const query = graphSearch.value.toLowerCase();
        const kind = kindFilter.value;
        const relation = relationFilter.value;
        const visibleNodes = nodes.filter((node) => (!kind || node.kind === kind) && (!query || textOfNode(node).includes(query)));
        const ids = new Set(visibleNodes.map((node) => node.id));
        const visibleEdges = edges.filter((edge) => ids.has(edge.source) && ids.has(edge.target) && (!relation || edge.relation === relation));
        return {{ visibleNodes, visibleEdges }};
      }}
      function positionNodes(visibleNodes) {{
        const byKind = {{}};
        visibleNodes.forEach((node) => {{
          byKind[node.kind] = byKind[node.kind] || [];
          byKind[node.kind].push(node);
        }});
        const kinds = Object.keys(byKind).sort();
        const positions = new Map();
        kinds.forEach((kind, kindIndex) => {{
          const column = byKind[kind];
          const x = 90 + (kindIndex * (820 / Math.max(kinds.length - 1, 1)));
          column.forEach((node, index) => {{
            const y = 70 + (index * (420 / Math.max(column.length - 1, 1)));
            positions.set(node.id, {{ x, y, color: palette[kindIndex % palette.length] }});
          }});
        }});
        return positions;
      }}
      function renderGraph() {{
        const {{ visibleNodes, visibleEdges }} = filteredGraph();
        const positions = positionNodes(visibleNodes);
        svg.innerHTML = '';
        visibleEdges.forEach((edge) => {{
          const source = positions.get(edge.source);
          const target = positions.get(edge.target);
          if (!source || !target) return;
          const line = document.createElementNS('http://www.w3.org/2000/svg', 'line');
          line.setAttribute('class', 'edge');
          line.setAttribute('x1', source.x);
          line.setAttribute('y1', source.y);
          line.setAttribute('x2', target.x);
          line.setAttribute('y2', target.y);
          line.setAttribute('data-relation', edge.relation);
          svg.appendChild(line);
        }});
        visibleNodes.forEach((node) => {{
          const position = positions.get(node.id);
          const group = document.createElementNS('http://www.w3.org/2000/svg', 'g');
          group.setAttribute('class', 'node');
          group.setAttribute('transform', `translate(${{position.x}}, ${{position.y}})`);
          group.addEventListener('click', () => {{
            selectedNode.textContent = JSON.stringify(node, null, 2);
          }});
          const circle = document.createElementNS('http://www.w3.org/2000/svg', 'circle');
          circle.setAttribute('r', node.kind === 'experiment' ? 16 : 11);
          circle.setAttribute('fill', position.color);
          const label = document.createElementNS('http://www.w3.org/2000/svg', 'text');
          label.setAttribute('x', 18);
          label.setAttribute('y', 4);
          label.textContent = node.attributes && node.attributes.name ? node.attributes.name : node.id.split(':').slice(-2).join(':');
          group.appendChild(circle);
          group.appendChild(label);
          svg.appendChild(group);
        }});
        nodeRows.innerHTML = visibleNodes.slice(0, 120).map((node) => (
          `<tr><td>${{node.id}}</td><td>${{node.kind}}</td><td><code>${{JSON.stringify(node.attributes || {{}})}}</code></td></tr>`
        )).join('');
      }}
      populateSelect(kindFilter, nodes.map((node) => node.kind));
      populateSelect(relationFilter, edges.map((edge) => edge.relation));
      renderCounts('kindCounts', atlas.kind_counts);
      renderCounts('relationCounts', atlas.relation_counts);
      [kindFilter, relationFilter, graphSearch].forEach((element) => element.addEventListener('input', renderGraph));
      [kindFilter, relationFilter].forEach((element) => element.addEventListener('change', renderGraph));
      renderGraph();
    </script>
  </main>
</body>
</html>
"""
