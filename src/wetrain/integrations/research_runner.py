"""Outer-loop AutoResearch helpers for foreign trainers."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from ..research import AutoResearchLoop, ResearchProposal, ResearchQuestion, ResearchReport
from ..research.utils import primary_metric_value


@dataclass(slots=True)
class ForeignTrialConfig:
    """One hyperparameter trial description for an external launcher."""

    name: str
    params: dict[str, Any]
    rationale: str = ""


def foreign_trial_runner(
    launch: Callable[[Mapping[str, Any]], Mapping[str, Any] | float],
    *,
    primary_metric: str = "loss",
) -> Callable[[ResearchProposal], Any]:
    """Wrap a foreign launcher so AutoResearchLoop can drive trials.

    ``launch(params)`` should run one full external training job and return
    either a metric float or a mapping. Nested ``{"metrics": {...}}`` payloads
    supply only the requested primary metric; another signal is never a fallback.
    Finite numeric values from completed trials are eligible for selection.
    """

    def _runner(proposal: ResearchProposal) -> Any:
        raw = launch(dict(proposal.variant))
        if isinstance(raw, (int, float)):
            return {"metric": raw, "status": "completed", "variant": dict(proposal.variant)}
        if not isinstance(raw, Mapping):
            return raw
        payload = dict(raw)
        payload["metric"] = primary_metric_value(payload, primary_metric)
        payload.setdefault("variant", dict(proposal.variant))
        payload.setdefault("status", "completed")
        return payload

    return _runner


def run_foreign_autotrain(
    *,
    question: str,
    trials: Sequence[ForeignTrialConfig],
    launch: Callable[[Mapping[str, Any]], Mapping[str, Any] | float],
    primary_metric: str = "loss",
    direction: str = "min",
    max_rounds: int = 1,
    name: str = "foreign-autotrain",
) -> ResearchReport:
    """Run a compact AutoResearch loop over foreign-framework trials."""
    proposals = [
        ResearchProposal.from_variant(
            proposal_id=trial.name,
            variant=dict(trial.params),
            hypothesis=trial.rationale or f"Try parameters for {trial.name}",
            rationale=trial.rationale or f"trial {trial.name}",
        )
        for trial in trials
    ]
    loop = AutoResearchLoop(
        question=ResearchQuestion(
            text=question,
            primary_metric=primary_metric,
            direction=direction,
        ),
        runner=foreign_trial_runner(launch, primary_metric=primary_metric),
        initial_proposals=proposals,
        name=name,
        max_rounds=max_rounds,
    )
    return loop.run()
