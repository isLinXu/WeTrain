"""Deterministic Flight Recorder & zero-GPU What-If Replay engine.

Records structured per-step training control telemetry (metrics, LR, PreCommitGate
verdicts, interventions, safe anchors) into an append-only ``.wtflight.jsonl`` log,
and enables offline counterfactual **What-If Replay** of candidate governance
policies against historical crash/collapse logs at zero GPU cost.
"""

from __future__ import annotations

import html
import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from time import time
from typing import Any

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
        clean_metrics = {
            str(k): float(v)
            for k, v in (raw_metrics.items() if isinstance(raw_metrics, Mapping) else ())
            if isinstance(v, (int, float)) and not isinstance(v, bool)
        }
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
        clean_metrics = {
            str(k): float(v)
            for k, v in metrics.items()
            if isinstance(v, (int, float)) and not isinstance(v, bool)
        }
        entry = FlightRecord(
            step=int(step),
            learning_rate=float(learning_rate),
            metrics=clean_metrics,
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

    def to_dict(self) -> dict[str, Any]:
        return {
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
                f"- **Total Replayed Steps**: `{self.total_steps}`",
                f"- **Original First Reject Step**: `{self.original_first_reject_step}`",
                f"- **Candidate First Reject Step**: `{self.candidate_first_reject_step}`",
                f"- **Early Warning Lead (steps)**: `{self.lead_steps}`",
                f"- **Rejects (orig -> candidate)**: `{self.original_reject_count} -> {self.candidate_reject_count}`",
                f"- **Candidate Rollbacks**: `{self.candidate_rollback_count}`",
                f"- **Estimated Saved Post-Reject Steps**: `{self.estimated_saved_steps}` "
                f"(`{self.estimated_saved_step_ratio * 100:.1f}%`)",
            ]
        )

    def to_html(self) -> str:
        """Render a self-contained, zero-dependency HTML + inline SVG replay report."""
        title = html.escape(Path(self.source_path).name)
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
            if idx in (0, n - 1) or not item.candidate_committed:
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
            "<style>body{font-family:system-ui,-apple-system,sans-serif;max-width:840px;margin:24px auto;"
            "padding:0 16px;color:#0f172a;} .kpis{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;"
            "margin:16px 0;} .card{border:1px solid #e2e8f0;border-radius:8px;padding:12px;background:#f8fafc;}"
            ".card b{font-size:20px;display:block;margin-top:4px;} table{width:100%;border-collapse:collapse;"
            "margin-top:16px;font-size:13px;} th,td{border:1px solid #e2e8f0;padding:6px 8px;text-align:left;}"
            "th{background:#f1f5f9;}</style></head><body>"
            f"<h1>WeTrain What-If Flight Replay Report: <code>{title}</code></h1>"
            "<div class='kpis'>"
            f"<div class='card'>Total Steps<b>{self.total_steps}</b></div>"
            f"<div class='card'>First Reject (Orig → Cand)<b>{self.original_first_reject_step} → {self.candidate_first_reject_step}</b></div>"
            f"<div class='card'>Early Lead<b>{self.lead_steps} steps</b></div>"
            f"<div class='card'>Est. Saved Compute<b>{self.estimated_saved_step_ratio * 100:.1f}%</b></div>"
            "</div>"
            f"<svg width='{width}' height='{height}' viewBox='0 0 {width} {height}' "
            "style='border:1px solid #e2e8f0;border-radius:8px;background:#fff;'>"
            + "".join(svg_nodes)
            + "</svg>"
            "<table><thead><tr><th>Step</th><th>Original</th><th>Candidate</th><th>Rollback</th><th>Reason</th></tr></thead>"
            f"<tbody>{''.join(rows_html)}</tbody></table></body></html>"
        )

    def export_html(self, output_path: str | Path) -> Path:
        """Write the self-contained HTML replay report to ``output_path``."""
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(self.to_html(), encoding="utf-8")
        return out


class FlightReplayer:
    """Replays historical ``.wtflight.jsonl`` logs against candidate ``PreCommitGatePolicy``."""

    def replay(
        self,
        path: str | Path,
        *,
        candidate_policy: PreCommitGatePolicy,
    ) -> ReplayDiffReport:
        records = FlightRecorder.load(path)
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

        saved_steps = max(0, lead_steps)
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
        )


__all__ = [
    "FlightRecord",
    "FlightRecorder",
    "FlightReplayer",
    "ReplayDiffReport",
    "ReplayStepOutcome",
]
