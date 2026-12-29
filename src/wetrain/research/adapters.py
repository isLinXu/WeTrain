from __future__ import annotations

from ..ops.search import SearchResult
from .report import ResearchReport
from .types import ResearchFinding, ResearchProposal, ResearchQuestion, ResearchRunResult
from .utils import artifact_manifest_path, best_run, safe_float, selection_rejection, selection_value


def research_report_from_search_result(
    question: ResearchQuestion,
    search: SearchResult,
    *,
    name: str = "search-research",
) -> ResearchReport:
    if search.metric != question.primary_metric:
        raise ValueError("SearchResult.metric must match ResearchQuestion.primary_metric; metrics cannot be relabeled.")
    proposals: list[ResearchProposal] = []
    runs: list[ResearchRunResult] = []
    for run in search.runs:
        proposal = ResearchProposal.from_variant(
            proposal_id=run.label,
            variant=run.variant,
            hypothesis=f"Variant {run.label} may improve {question.primary_metric}.",
            rationale="converted from SearchResult",
            round_index=run.round_index,
            metadata={"proposal_agent": run.proposal_agent},
        )
        proposals.append(proposal)
        runs.append(
            ResearchRunResult(
                proposal_id=proposal.id,
                label=run.label,
                variant=dict(run.variant),
                metric=safe_float(run.metric),
                status=run.result.state.status,
                round_index=run.round_index,
                best_metric=safe_float(run.result.state.best_metric),
                artifact_manifest=artifact_manifest_path(run.result),
                metadata={"proposal_agent": run.proposal_agent},
            )
        )

    current_best = best_run(runs, question.direction, selection_metric=question.selection_metric)
    current_value = selection_value(current_best, question.selection_metric) if current_best is not None else None
    finding = ResearchFinding(
        question=question,
        summary=(
            f"Search best proposal {current_best.proposal_id} has {question.selection_metric}={current_value}."
            if current_best is not None
            else "Search produced no run with the primary metric."
        ),
        best_proposal_id=current_best.proposal_id if current_best is not None else None,
        best_metric=current_value,
        evidence=[
            f"{run.label}: {question.selection_metric}={selection_value(run, question.selection_metric)}"
            for run in runs
            if selection_rejection(run, question.selection_metric) is None
        ],
        next_actions=["Review the best search variant and run a workload-specific validation suite."],
        confidence="medium" if current_best is not None else "low",
    )
    return ResearchReport(
        name=name,
        question=question,
        passed=current_best is not None,
        rounds_completed=max((run.round_index for run in runs), default=-1) + 1,
        proposals=proposals,
        runs=runs,
        finding=finding,
    )
