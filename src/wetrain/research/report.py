from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..memory import MemoryGraph, MemoryGraphEdge, MemoryGraphNode
from .types import ResearchFinding, ResearchProposal, ResearchQuestion, ResearchRunResult
from .utils import best_run, selection_rejection, selection_value


@dataclass(slots=True)
class ResearchReport:
    name: str
    question: ResearchQuestion
    passed: bool
    rounds_completed: int
    proposals: list[ResearchProposal]
    runs: list[ResearchRunResult]
    finding: ResearchFinding
    report_path: Path | None = None
    graph_path: Path | None = None

    @property
    def best_run(self) -> ResearchRunResult | None:
        return best_run(self.runs, self.question.direction, selection_metric=self.question.selection_metric)

    def to_dict(self) -> dict[str, Any]:
        best = self.best_run
        best_value = selection_value(best, self.question.selection_metric) if best is not None else None
        return {
            "name": self.name,
            "question": self.question.to_dict(),
            "passed": self.passed,
            "rounds_completed": self.rounds_completed,
            "proposals": [proposal.to_dict() for proposal in self.proposals],
            "runs": [run.to_dict() for run in self.runs],
            "best_run": best.to_dict() if best is not None else None,
            "selection_exclusions": [
                {"proposal_id": run.proposal_id, "label": run.label, "status": run.status,
                 "reason": reason}
                for run in self.runs
                if (reason := selection_rejection(run, self.question.selection_metric)) is not None
            ],
            "finding": self.finding.to_dict(),
            "report_path": str(self.report_path) if self.report_path is not None else None,
            "graph_path": str(self.graph_path) if self.graph_path is not None else None,
            "summary": {
                "proposal_count": len(self.proposals),
                "run_count": len(self.runs),
                "failed_run_count": sum(1 for run in self.runs if run.status in {"failed", "error"}),
                "selection_metric": self.question.selection_metric,
                "best_selection_value": best_value,
                "best_metric": best.metric if best is not None else None,
                "target_reached": self.question.reached(best_value),
            },
        }

    def memory_graph(self) -> MemoryGraph:
        root_id = f"research:{self.name}"
        question_id = f"{root_id}:question"
        nodes: list[MemoryGraphNode] = [
            MemoryGraphNode(
                id=root_id,
                kind="research",
                attributes={
                    "name": self.name,
                    "passed": self.passed,
                    "rounds_completed": self.rounds_completed,
                    "selection_metric": self.question.selection_metric,
                },
            ),
            MemoryGraphNode(
                id=question_id,
                kind="research_question",
                attributes=self.question.to_dict(),
            ),
        ]
        edges: list[MemoryGraphEdge] = [
            MemoryGraphEdge(source=root_id, target=question_id, relation="asks"),
        ]

        best = self.best_run
        for proposal in self.proposals:
            hypothesis_id = f"{root_id}:hypothesis:{proposal.hypothesis.id}"
            proposal_id = f"{root_id}:proposal:{proposal.id}"
            nodes.append(
                MemoryGraphNode(
                    id=hypothesis_id,
                    kind="research_hypothesis",
                    attributes=proposal.hypothesis.to_dict(),
                )
            )
            nodes.append(
                MemoryGraphNode(
                    id=proposal_id,
                    kind="research_proposal",
                    attributes={
                        "id": proposal.id,
                        "variant": dict(proposal.variant),
                        "priority": proposal.priority,
                        "risk": proposal.risk,
                        "round_index": proposal.round_index,
                        "approved": proposal.approved,
                    },
                )
            )
            edges.append(MemoryGraphEdge(source=question_id, target=hypothesis_id, relation="has_hypothesis"))
            edges.append(MemoryGraphEdge(source=hypothesis_id, target=proposal_id, relation="proposes"))

        for run in self.runs:
            run_id = f"{root_id}:run:{run.label}"
            proposal_id = f"{root_id}:proposal:{run.proposal_id}"
            nodes.append(MemoryGraphNode(id=run_id, kind="research_run", attributes=run.to_dict()))
            edges.append(MemoryGraphEdge(source=proposal_id, target=run_id, relation="evaluated_by"))
            if best is not None and run.label == best.label:
                edges.append(MemoryGraphEdge(source=root_id, target=run_id, relation="selected_best"))

        finding_id = f"{root_id}:finding"
        nodes.append(
            MemoryGraphNode(
                id=finding_id,
                kind="research_finding",
                attributes=self.finding.to_dict(),
            )
        )
        edges.append(MemoryGraphEdge(source=root_id, target=finding_id, relation="concludes"))
        if best is not None:
            edges.append(MemoryGraphEdge(source=finding_id, target=f"{root_id}:run:{best.label}", relation="supported_by"))
        return MemoryGraph(nodes=nodes, edges=edges)

    def save(self, output_dir: str | Path) -> "ResearchReport":
        root = Path(output_dir)
        root.mkdir(parents=True, exist_ok=True)
        self.report_path = root / "research-report.json"
        self.graph_path = root / "research-graph.json"
        self.graph_path.write_text(json.dumps(self.memory_graph().to_dict(), indent=2, sort_keys=True), encoding="utf-8")
        self.report_path.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True), encoding="utf-8")
        return self
