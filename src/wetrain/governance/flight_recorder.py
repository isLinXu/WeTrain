"""Deterministic Flight Recorder & zero-GPU What-If Replay engine.

Records structured per-step training control telemetry (metrics, LR, PreCommitGate
verdicts, interventions, safe anchors) into an append-only ``.wtflight.jsonl`` log,
and enables offline counterfactual **What-If Replay** of candidate governance
policies against historical crash/collapse logs at zero GPU cost.
"""

from __future__ import annotations

import csv
import html
import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from time import time
from typing import Any

from wetrain.governance._metrics import scalar_metrics
from wetrain.governance.pre_commit_gate import (
    PreCommitDecision,
    PreCommitGate,
    PreCommitGatePolicy,
)


@dataclass(slots=True)
class FlightRecord:
    """Single immutable training control-plane event."""

    step: int
    learning_rate: float
    metrics: dict[str, float]
    committed: bool = True
    rolled_back: bool = False
    pre_commit_reason: str = "healthy"
    anchor_path: str | None = None
    interventions: dict[str, Any] = field(default_factory=dict)
    tags: dict[str, Any] = field(default_factory=dict)
    timestamp_s: float = field(default_factory=time)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> FlightRecord:
        raw_metrics = payload.get("metrics", {})
        clean_metrics = scalar_metrics(raw_metrics) if isinstance(raw_metrics, Mapping) else {}
        return cls(
            step=int(payload["step"]),
            learning_rate=float(payload.get("learning_rate", 0.0)),
            metrics=clean_metrics,
            committed=bool(payload.get("committed", True)),
            rolled_back=bool(payload.get("rolled_back", False)),
            pre_commit_reason=str(payload.get("pre_commit_reason", "healthy")),
            anchor_path=(
                str(payload["anchor_path"]) if payload.get("anchor_path") is not None else None
            ),
            interventions=dict(payload.get("interventions", {}))
            if isinstance(payload.get("interventions"), Mapping)
            else {},
            tags=dict(payload.get("tags", {}))
            if isinstance(payload.get("tags"), Mapping)
            else {},
            timestamp_s=float(payload.get("timestamp_s", 0.0)),
        )


class FlightRecorder:
    """Append-only low-overhead JSONL flight recorder for training runs."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._records_written = 0

    def record(
        self,
        *,
        step: int,
        learning_rate: float,
        metrics: Mapping[str, Any],
        decision: PreCommitDecision | None = None,
        anchor_path: str | None = None,
        interventions: Mapping[str, Any] | None = None,
        tags: Mapping[str, Any] | None = None,
    ) -> FlightRecord:
        entry = FlightRecord(
            step=int(step),
            learning_rate=float(learning_rate),
            metrics=scalar_metrics(metrics),
            committed=decision.commit if decision is not None else True,
            rolled_back=decision.should_rollback if decision is not None else False,
            pre_commit_reason=decision.reason if decision is not None else "healthy",
            anchor_path=anchor_path or (decision.safe_anchor_path if decision is not None else None),
            interventions=dict(interventions or {}),
            tags=dict(tags or {}),
        )
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry.to_dict(), ensure_ascii=False) + "\n")
        self._records_written += 1
        return entry

    @property
    def records_written(self) -> int:
        return self._records_written

    @staticmethod
    def load(path: str | Path) -> list[FlightRecord]:
        p = Path(path)
        if not p.exists():
            return []
        out: list[FlightRecord] = []
        with p.open("r", encoding="utf-8") as fh:
            for line in fh:
                stripped = line.strip()
                if not stripped:
                    continue
                out.append(FlightRecord.from_dict(json.loads(stripped)))
        return out


@dataclass(slots=True)
class ReplayStepOutcome:
    """Comparison of original vs candidate policy decision at one step."""

    step: int
    original_committed: bool
    candidate_committed: bool
    candidate_rolled_back: bool
    candidate_reason: str


@dataclass(slots=True)
class ReplayDiffReport:
    """Zero-GPU What-If Replay report comparing original run against a candidate policy."""

    source_path: str
    total_steps: int
    original_first_reject_step: int | None
    candidate_first_reject_step: int | None
    lead_steps: int
    original_reject_count: int
    candidate_reject_count: int
    candidate_rollback_count: int
    estimated_saved_steps: int
    estimated_saved_step_ratio: float
    step_outcomes: list[ReplayStepOutcome] = field(default_factory=list)
    assumed_commits: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            **({"assumed_commits": self.assumed_commits} if self.source_path.lower().endswith(".csv") else {}),
            "source_path": self.source_path,
            "total_steps": self.total_steps,
            "original_first_reject_step": self.original_first_reject_step,
            "candidate_first_reject_step": self.candidate_first_reject_step,
            "lead_steps": self.lead_steps,
            "original_reject_count": self.original_reject_count,
            "candidate_reject_count": self.candidate_reject_count,
            "candidate_rollback_count": self.candidate_rollback_count,
            "estimated_saved_steps": self.estimated_saved_steps,
            "estimated_saved_step_ratio": round(self.estimated_saved_step_ratio, 4),
        }

    def to_markdown(self) -> str:
        return "\n".join(
            [
                f"# WeTrain What-If Flight Replay Report (`{Path(self.source_path).name}`)",
                "",
                *(["CSV has no committed column. Baseline assumes all logged updates ran."] if self.assumed_commits else []),
                f"- **Total Replayed Steps**: `{self.total_steps}`",
                f"- **Original First Reject Step**: `{self.original_first_reject_step}`",
                f"- **Candidate First Reject Step**: `{self.candidate_first_reject_step}`",
                f"- **Steps to first original rejection or log end**: `{self.lead_steps}`",
                f"- **Rejects (orig -> candidate)**: `{self.original_reject_count} -> {self.candidate_reject_count}`",
                f"- **Candidate Rollback Requests**: `{self.candidate_rollback_count}`",
                f"- **Logged rows in warning window**: `{self.estimated_saved_steps}` "
                f"(`{self.estimated_saved_step_ratio * 100:.1f}%`)",
                "",
                "Replay compares logged decisions only. It does not measure compute savings or accuracy.",
            ]
        )

    def to_html(self) -> str:
        """Render a self-contained, zero-dependency HTML + inline SVG replay report."""
        title = html.escape(Path(self.source_path).name)
        baseline = "Baseline assumes all logged updates ran. " if self.assumed_commits else ""
        width, height = 680, 120
        n = max(1, len(self.step_outcomes))
        svg_nodes: list[str] = [
            f'<line x1="20" y1="60" x2="{width - 20}" y2="60" stroke="#cbd5e1" stroke-width="2"/>'
        ]
        for idx, item in enumerate(self.step_outcomes):
            x = 20 + (idx * (width - 40) / max(1, n - 1)) if n > 1 else width / 2
            color = "#10b981" if item.candidate_committed else "#ef4444"
            r = 7 if not item.candidate_committed else 5
            svg_nodes.append(
                f'<circle cx="{x:.1f}" cy="60" r="{r}" fill="{color}">'
                f"<title>Step {item.step}: {html.escape(item.candidate_reason)}</title></circle>"
            )
            if idx in (0, n - 1) or (n <= 16 and not item.candidate_committed):
                svg_nodes.append(
                    f'<text x="{x:.1f}" y="90" text-anchor="middle" font-size="11" fill="#475569">S{item.step}</text>'
                )

        rows_html = []
        for item in self.step_outcomes:
            orig_badge = "COMMIT" if item.original_committed else "REJECT"
            cand_badge = "COMMIT" if item.candidate_committed else "REJECT"
            row_cls = "" if item.candidate_committed else ' style="background:#fef2f2;"'
            rows_html.append(
                f"<tr{row_cls}><td>{item.step}</td><td>{orig_badge}</td>"
                f"<td><strong>{cand_badge}</strong></td>"
                f"<td>{'YES' if item.candidate_rolled_back else 'NO'}</td>"
                f"<td><code>{html.escape(item.candidate_reason)}</code></td></tr>"
            )

        return (
            "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
            f"<title>WeTrain What-If Replay — {title}</title>"
            '<meta name="viewport" content="width=device-width,initial-scale=1">'
            "<style>body{overflow-wrap:anywhere;font-family:system-ui,-apple-system,sans-serif;max-width:840px;margin:24px auto;"
            "padding:0 16px;color:#0f172a;} .kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;"
            "margin:16px 0;} .card{border:1px solid #e2e8f0;border-radius:8px;padding:12px;background:#f8fafc;}"
            ".card b{font-size:20px;display:block;margin-top:4px;} table{width:100%;border-collapse:collapse;"
            "margin-top:16px;font-size:13px;} th,td{border:1px solid #e2e8f0;padding:6px 8px;text-align:left;}"
            "th{background:#f1f5f9;}svg{max-width:100%;height:auto}.decisions{overflow-x:auto}"
            "h1{font-size:23px}h1 code{display:block;font-size:15px;color:#475569;margin-top:8px}"
            "@media(max-width:700px){body{font-size:14px;margin:12px auto}.kpis{grid-template-columns:1fr 1fr}"
            ".card{padding:8px}table,thead,tbody{display:block}tr{display:grid;grid-template-columns:1fr 1.5fr 1.5fr}"
            "th:nth-child(n+4){display:none}td:nth-child(n+4){grid-column:1/-1;color:#475569;border-top:0}"
            "td:nth-child(4)::before{content:'Rollback requested: '}td:nth-child(5)::before{content:'Reason: '}"
            "tbody tr{margin-bottom:10px}th,td{border-right:0;border-left:0}}</style></head><body>"
            f"<h1>WeTrain What-If Flight Replay Report <code>{title}</code></h1>"
            f"<p>{baseline}Replay compares logged decisions only. It does not measure compute savings or accuracy.</p>"
            "<strong>Original → Candidate</strong>"
            "<div class='kpis'>"
            f"<div class='card'>Logged steps<b>{self.total_steps}</b></div>"
            f"<div class='card'>First rejection<b>{self.original_first_reject_step if self.original_first_reject_step is not None else '—'} → "
            f"{self.candidate_first_reject_step if self.candidate_first_reject_step is not None else '—'}</b></div>"
            f"<div class='card'>Rejections<b>{self.original_reject_count} → {self.candidate_reject_count}</b></div>"
            f"<div class='card'>Decision changes<b>{sum(o.original_committed != o.candidate_committed for o in self.step_outcomes)}</b></div>"
            "</div>"
            f"<svg width='{width}' height='{height}' viewBox='0 0 {width} {height}' "
            "style='border:1px solid #e2e8f0;border-radius:8px;background:#fff;'>"
            + "".join(svg_nodes)
            + "</svg>"
            "<div class='decisions'><table><thead><tr><th>Step</th><th>Original</th><th>Candidate</th><th>Rollback requested</th><th>Reason</th></tr></thead>"
            f"<tbody>{''.join(rows_html)}</tbody></table></div></body></html>"
        )

    def export_html(self, output_path: str | Path) -> Path:
        """Write the self-contained HTML replay report to ``output_path``."""
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(self.to_html(), encoding="utf-8")
        return out


def _load_metric_csv(path: Path, policy: PreCommitGatePolicy) -> tuple[list[FlightRecord], bool]:
    """Read only the columns selected by the policy, without loading a training framework."""
    metrics = set()
    if policy.max_grad_norm is not None:
        metrics.add(policy.grad_norm_metric)
    if policy.max_kl is not None:
        metrics.add(policy.kl_metric)
    if policy.max_loss_ratio is not None:
        metrics.add(policy.loss_metric)
    if not metrics or metrics.intersection({"step", "committed", ""}):
        raise ValueError("Select a CSV metric with a threshold, e.g. --max-grad-norm 6")
    records: list[FlightRecord] = []
    with path.open(encoding="utf-8-sig", newline="") as fh:
        rows = csv.DictReader(fh, strict=True)
        fields = rows.fieldnames or []
        if len(fields) != len(set(fields)):
            raise ValueError("CSV contains duplicate column names")
        missing = (metrics | {"step"}).difference(fields)
        if missing:
            raise ValueError(f"Missing CSV column(s): {', '.join(sorted(missing))}")
        columns = sorted(metrics)
        for row in rows:
            if None in row or None in row.values():
                raise ValueError(f"CSV line {rows.line_num}: wrong number of fields")
            try:
                step = int(row["step"])
                values = {k: float(row[k]) for k in columns}
            except ValueError as exc:
                raise ValueError(f"CSV line {rows.line_num}: expected an integer step and numeric metrics") from exc
            if step < 0 or (records and step <= records[-1].step):
                raise ValueError(f"CSV line {rows.line_num}: steps must be nonnegative and strictly increasing")
            flag = row.get("committed", "true").strip().lower()
            if flag not in {"true", "false", "1", "0"}:
                raise ValueError(f"CSV line {rows.line_num}: committed must be true, false, 1 or 0")
            records.append(FlightRecord(step, 0.0, values, committed=flag in {"true", "1"}))
    return records, "committed" not in fields


class FlightReplayer:
    """Replay a WeTrain flight log or CSV of selected metrics under a candidate policy."""

    def replay(
        self,
        path: str | Path,
        *,
        candidate_policy: PreCommitGatePolicy,
        require_metrics: bool = False,
    ) -> ReplayDiffReport:
        assumed_commits = False
        if Path(path).suffix.lower() == ".csv":
            records, assumed_commits = _load_metric_csv(Path(path), candidate_policy)
        else:
            records = FlightRecorder.load(path)
            if records and require_metrics:
                for limit, key in (
                    (candidate_policy.max_kl, candidate_policy.kl_metric),
                    (candidate_policy.max_grad_norm, candidate_policy.grad_norm_metric),
                    (candidate_policy.max_loss_ratio, candidate_policy.loss_metric),
                ):
                    if limit is not None and not any(key in rec.metrics for rec in records):
                        raise ValueError(f"No recorded values for metric {key!r}. Check the metric name.")
        gate = PreCommitGate(candidate_policy)
        gate.record_anchor(step=0, path="replay://init-anchor")

        orig_first_reject: int | None = None
        cand_first_reject: int | None = None
        orig_rejects = 0
        cand_rejects = 0
        cand_rollbacks = 0
        outcomes: list[ReplayStepOutcome] = []

        for rec in records:
            if not rec.committed:
                orig_rejects += 1
                if orig_first_reject is None:
                    orig_first_reject = rec.step

            decision = gate.evaluate(step=rec.step, metrics=rec.metrics)
            if decision.commit and decision.should_save_anchor:
                gate.record_anchor(step=rec.step, path=rec.anchor_path or f"replay://anchor-s{rec.step}")
            if not decision.commit:
                cand_rejects += 1
                if cand_first_reject is None:
                    cand_first_reject = rec.step
                if decision.should_rollback:
                    cand_rollbacks += 1
                    gate.reset_reject_streak()

            outcomes.append(
                ReplayStepOutcome(
                    step=rec.step,
                    original_committed=rec.committed,
                    candidate_committed=decision.commit,
                    candidate_rolled_back=decision.should_rollback,
                    candidate_reason=decision.reason,
                )
            )

        lead_steps = 0
        if cand_first_reject is not None:
            if orig_first_reject is not None:
                lead_steps = orig_first_reject - cand_first_reject
            elif records:
                # Original run never rejected; candidate caught an unguarded spike before end.
                lead_steps = records[-1].step - cand_first_reject

        # Sparse logs contain fewer rows than optimizer steps. Count observations
        # in the lead window for the historical estimated_saved_* fields.
        saved_steps = 0
        if cand_first_reject is not None and lead_steps > 0:
            end = cand_first_reject + lead_steps
            saved_steps = sum(cand_first_reject <= rec.step < end for rec in records)
        saved_ratio = (saved_steps / len(records)) if records else 0.0
        return ReplayDiffReport(
            source_path=str(path),
            total_steps=len(records),
            original_first_reject_step=orig_first_reject,
            candidate_first_reject_step=cand_first_reject,
            lead_steps=lead_steps,
            original_reject_count=orig_rejects,
            candidate_reject_count=cand_rejects,
            candidate_rollback_count=cand_rollbacks,
            estimated_saved_steps=saved_steps,
            estimated_saved_step_ratio=saved_ratio,
            step_outcomes=outcomes,
            assumed_commits=assumed_commits,
        )


__all__ = [
    "FlightRecord",
    "FlightRecorder",
    "FlightReplayer",
    "ReplayDiffReport",
    "ReplayStepOutcome",
]
