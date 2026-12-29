from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from itertools import product
from pathlib import Path
from typing import Any

from ..core.runtime_types import RuntimeResult
from .report import ResearchReport
from .types import (
    ResearchContext,
    ResearchFinding,
    ResearchProposal,
    ResearchProposalGenerator,
    ResearchQuestion,
    ResearchRunner,
    ResearchRunResult,
)
from .utils import (
    artifact_manifest_path,
    best_run,
    primary_metric_value,
    safe_float,
    selection_rejection,
    selection_value,
    variant_key,
)


@dataclass
class AutoResearchLoop:
    question: ResearchQuestion
    runner: ResearchRunner
    initial_proposals: list[ResearchProposal] = field(default_factory=list)
    proposal_generator: ResearchProposalGenerator | None = None
    name: str = "auto-research"
    max_rounds: int = 1
    max_proposals_per_round: int | None = None
    output_dir: Path | None = None
    stop_on_target: bool = True
    stagnation_rounds: int | None = None
    min_improvement: float = 0.0
    convergence_patience: int | None = None
    min_improvement_ratio: float = 0.0
    memory_retriever: Any | None = None

    def __post_init__(self) -> None:
        self.output_dir = Path(self.output_dir) if self.output_dir is not None else None
        if self.max_rounds <= 0:
            raise ValueError("AutoResearchLoop.max_rounds must be greater than 0.")
        if not self.initial_proposals and self.proposal_generator is None:
            raise ValueError("AutoResearchLoop needs initial_proposals or a proposal_generator.")
        if self.stagnation_rounds is not None and self.stagnation_rounds <= 0:
            raise ValueError("AutoResearchLoop.stagnation_rounds must be positive when set.")
        if self.convergence_patience is not None and self.convergence_patience <= 0:
            raise ValueError("AutoResearchLoop.convergence_patience must be positive when set.")
        if self.min_improvement_ratio < 0:
            raise ValueError("AutoResearchLoop.min_improvement_ratio must be non-negative.")

    def run(self) -> ResearchReport:
        proposals_seen: list[ResearchProposal] = []
        runs: list[ResearchRunResult] = []
        variant_keys: set[tuple[tuple[str, str], ...]] = set()
        rounds_completed = 0
        best_value: float | None = None
        stagnant_rounds = 0

        for round_index in range(self.max_rounds):
            context = ResearchContext(
                question=self.question,
                round_index=round_index,
                completed_runs=list(runs),
                best_run=best_run(runs, self.question.direction, selection_metric=self.question.selection_metric),
                similar_experiments=self._similar_experiments(runs) if round_index > 0 else [],
            )
            prepared = self._prepare_proposals(
                self._round_proposals(context),
                round_index=round_index,
                variant_keys=variant_keys,
            )
            if not prepared:
                break
            proposals_seen.extend(prepared)
            for proposal in prepared:
                runs.append(self._run_proposal(proposal))
            rounds_completed = round_index + 1
            current_best = best_run(runs, self.question.direction, selection_metric=self.question.selection_metric)
            current_value = selection_value(current_best, self.question.selection_metric) if current_best is not None else None
            if self.stop_on_target and current_best is not None and self.question.reached(current_value):
                break
            patience = self.convergence_patience or self.stagnation_rounds
            if patience is not None and current_value is not None:
                improved = self._improved(current_value, best_value)
                if best_value is not None and self.min_improvement_ratio > 0:
                    ratio = abs(current_value - best_value) / max(abs(best_value), 1e-12)
                    improved = improved and ratio >= self.min_improvement_ratio
                best_value = current_value if improved else best_value
                stagnant_rounds = 0 if improved else stagnant_rounds + 1
                if stagnant_rounds >= patience:
                    break

        report = ResearchReport(
            name=self.name,
            question=self.question,
            passed=best_run(runs, self.question.direction, selection_metric=self.question.selection_metric) is not None,
            rounds_completed=rounds_completed,
            proposals=proposals_seen,
            runs=runs,
            finding=self._build_finding(runs),
        )
        if self.output_dir is not None:
            report.save(self.output_dir)
        return report

    def _improved(self, value: float, best_value: float | None) -> bool:
        if best_value is None:
            return True
        if self.question.direction == "min":
            return value < best_value - self.min_improvement
        return value > best_value + self.min_improvement

    def _similar_experiments(self, runs: list[ResearchRunResult]) -> list[dict[str, Any]]:
        if self.memory_retriever is None:
            return []
        method = getattr(self.memory_retriever, "recommend_research_context", None)
        if not callable(method):
            return []
        try:
            result = method(self.question, runs)
        except Exception:  # noqa: BLE001
            return []
        return [dict(item) for item in result if isinstance(item, Mapping)]

    def _round_proposals(self, context: ResearchContext) -> list[ResearchProposal]:
        if context.round_index == 0 and self.initial_proposals:
            return list(self.initial_proposals)
        if self.proposal_generator is None:
            return []
        return list(self.proposal_generator(context))

    def _prepare_proposals(
        self,
        proposals: list[ResearchProposal],
        *,
        round_index: int,
        variant_keys: set[tuple[tuple[str, str], ...]],
    ) -> list[ResearchProposal]:
        prepared: list[ResearchProposal] = []
        candidates = sorted(proposals, key=lambda item: item.priority, reverse=True)
        for proposal in candidates:
            if proposal.approved is False:
                continue
            key = variant_key(proposal.variant)
            if key in variant_keys:
                continue
            proposal.round_index = round_index
            variant_keys.add(key)
            prepared.append(proposal)
            if self.max_proposals_per_round is not None and len(prepared) >= self.max_proposals_per_round:
                break
        return prepared

    def _run_proposal(self, proposal: ResearchProposal) -> ResearchRunResult:
        try:
            raw = self.runner(proposal)
            return coerce_run_result(raw, proposal=proposal, question=self.question)
        except Exception as exc:  # noqa: BLE001
            return ResearchRunResult(
                proposal_id=proposal.id,
                label=proposal.id,
                variant=dict(proposal.variant),
                metric=None,
                status="failed",
                round_index=proposal.round_index,
                metadata={"exception": repr(exc)},
            )

    def _build_finding(self, runs: list[ResearchRunResult]) -> ResearchFinding:
        current_best = best_run(runs, self.question.direction, selection_metric=self.question.selection_metric)
        if current_best is None:
            return ResearchFinding(
                question=self.question,
                summary=f"No completed research run produced a finite numeric {self.question.selection_metric}.",
                best_proposal_id=None,
                best_metric=None,
                evidence=[],
                next_actions=["Inspect run statuses, missing/invalid selection metrics and runner exceptions."],
                confidence="low",
            )

        evidence = [
            f"{run.label}: {self.question.selection_metric}={selection_value(run, self.question.selection_metric)}"
            for run in sorted(runs, key=lambda item: (item.round_index, item.label))
            if selection_rejection(run, self.question.selection_metric) is None
        ]
        current_value = selection_value(current_best, self.question.selection_metric)
        target_reached = self.question.reached(current_value)
        next_actions = (
            ["Promote the best proposal to a workload-specific soak test."]
            if target_reached
            else ["Generate another proposal round around the best variant.", "Run a longer workload-specific soak test."]
        )
        return ResearchFinding(
            question=self.question,
            summary=(
                f"Best proposal {current_best.proposal_id} reached "
                f"{self.question.selection_metric}={current_value}."
                if target_reached
                else f"Best proposal {current_best.proposal_id} currently has "
                f"{self.question.selection_metric}={current_value}."
            ),
            best_proposal_id=current_best.proposal_id,
            best_metric=current_value,
            evidence=evidence,
            next_actions=next_actions,
            confidence="medium" if len(evidence) > 1 else "low",
        )


def make_grid_research_proposals(
    parameter_grid: Mapping[str, list[Any]],
    *,
    hypothesis: str,
    id_prefix: str = "proposal",
    rationale: str = "grid search proposal",
    priority: float = 0.5,
    risk: str = "low",
) -> list[ResearchProposal]:
    keys = list(parameter_grid)
    if not keys:
        return []
    proposals: list[ResearchProposal] = []
    values = [parameter_grid[key] for key in keys]
    for index, combination in enumerate(product(*values)):
        variant = dict(zip(keys, combination, strict=False))
        proposals.append(
            ResearchProposal.from_variant(
                proposal_id=f"{id_prefix}-{index}",
                variant=variant,
                hypothesis=hypothesis,
                rationale=rationale,
                priority=priority,
                risk=risk,
            )
        )
    return proposals


@dataclass
class MemoryGuidedProposalGenerator:
    """RSI outer-loop proposal generator driven by past runs and causal mutation outcomes."""

    lr_key: str = "learning_rate"
    patience_key: str = "patience"
    reduce_factor_key: str = "reduce_factor"
    lr_multipliers: tuple[float, ...] = (0.5, 1.5)
    min_lr: float = 1e-6
    max_lr: float = 1.0
    min_patience: int = 1
    max_patience: int = 50
    min_reduce_factor: float = 0.1
    max_reduce_factor: float = 0.9

    def __call__(self, context: ResearchContext) -> list[ResearchProposal]:
        best = context.best_run
        if best is None and context.completed_runs:
            best = context.completed_runs[-1]
        if best is None:
            return []

        base_variant = dict(best.variant)
        base_lr = safe_float(base_variant.get(self.lr_key)) or 0.05
        base_patience = int(base_variant.get(self.patience_key, 3))
        base_factor = safe_float(base_variant.get(self.reduce_factor_key)) or 0.5
        learned_knobs: dict[str, Any] = {}
        meta = getattr(best, "metadata", None)
        if isinstance(meta, Mapping):
            knobs_map = meta.get("policy_knobs")
            if isinstance(knobs_map, Mapping):
                for agent_knobs in knobs_map.values():
                    if isinstance(agent_knobs, Mapping):
                        for k, v in agent_knobs.items():
                            if k not in learned_knobs:
                                learned_knobs[k] = v
        if learned_knobs:
            if self.patience_key in learned_knobs:
                base_patience = int(learned_knobs[self.patience_key])
            if self.reduce_factor_key in learned_knobs:
                base_factor = safe_float(learned_knobs[self.reduce_factor_key]) or base_factor

        harmful_count = 0
        improved_count = 0
        rolled_back_count = 0
        best_positive_lr: float | None = None

        for ev in context.similar_experiments:
            cat = ev.get("category")
            if cat == "harmful" or ev.get("rolled_back"):
                harmful_count += 1
                if ev.get("rolled_back"):
                    rolled_back_count += 1
            elif cat == "improved":
                improved_count += 1
                ctx = ev.get("context")
                if isinstance(ctx, Mapping) and best_positive_lr is None:
                    best_positive_lr = safe_float(ctx.get("learning_rate"))

        for run in context.completed_runs:
            meta = run.metadata or {}
            rolled_back_count += int(meta.get("rollback_count", 0) or 0)
            harmful_count += int(meta.get("harmful_outcomes", 0) or 0)
            improved_count += int(meta.get("improved_outcomes", 0) or 0)

        proposals: list[ResearchProposal] = []
        r_idx = context.round_index

        if rolled_back_count > 0 or harmful_count > improved_count:
            # Causal feedback indicates overly aggressive interventions or high LR caused regressions.
            safer_patience = min(self.max_patience, base_patience + 2)
            safer_factor = min(self.max_reduce_factor, round(base_factor + 0.15, 4))
            safer_lr = max(self.min_lr, round(base_lr * 0.6, 6))
            proposals.append(
                ResearchProposal.from_variant(
                    proposal_id=f"rsi-r{r_idx}-stabilize",
                    variant={
                        **base_variant,
                        self.lr_key: safer_lr,
                        self.patience_key: safer_patience,
                        self.reduce_factor_key: safer_factor,
                    },
                    hypothesis=(
                        "Past interventions triggered rollbacks/harmful outcomes; "
                        "moderating initial LR and increasing agent patience will prevent divergence."
                    ),
                    rationale=f"stabilize around {best.proposal_id} (harmful={harmful_count}, rollbacks={rolled_back_count})",
                    priority=0.95,
                    risk="low",
                    round_index=r_idx,
                )
            )

        if improved_count > 0:
            # Positive causal signal: refine around the best known learning rate and tighten responsiveness.
            faster_patience = max(self.min_patience, base_patience - 1)
            decisive_factor = max(self.min_reduce_factor, round(base_factor - 0.1, 4))
            anchor_lr = best_positive_lr if best_positive_lr is not None else base_lr
            proposals.append(
                ResearchProposal.from_variant(
                    proposal_id=f"rsi-r{r_idx}-exploit",
                    variant={
                        **base_variant,
                        self.lr_key: round(min(self.max_lr, max(self.min_lr, anchor_lr)), 6),
                        self.patience_key: faster_patience,
                        self.reduce_factor_key: decisive_factor,
                    },
                    hypothesis=(
                        "Historical interventions yielded positive causal reward; "
                        "tightening agent patience and decay factor will accelerate convergence."
                    ),
                    rationale=f"exploit positive outcomes from {best.proposal_id} (improved={improved_count})",
                    priority=0.90,
                    risk="low",
                    round_index=r_idx,
                )
            )

        for idx, mult in enumerate(self.lr_multipliers):
            cand_lr = round(min(self.max_lr, max(self.min_lr, base_lr * mult)), 6)
            if abs(cand_lr - base_lr) <= 1e-12:
                continue
            proposals.append(
                ResearchProposal.from_variant(
                    proposal_id=f"rsi-r{r_idx}-explore-{idx}",
                    variant={**base_variant, self.lr_key: cand_lr},
                    hypothesis=f"Local exploration around best {self.lr_key}={base_lr} with multiplier {mult}.",
                    rationale=f"local refinement around {best.proposal_id}",
                    priority=0.70 - 0.05 * idx,
                    risk="medium",
                    round_index=r_idx,
                )
            )

        return proposals


def coerce_run_result(
    raw: ResearchRunResult | RuntimeResult | Mapping[str, Any],
    *,
    proposal: ResearchProposal,
    question: ResearchQuestion,
) -> ResearchRunResult:
    if isinstance(raw, ResearchRunResult):
        return raw
    if isinstance(raw, RuntimeResult):
        outcomes = raw.state.diagnostics.get("mutation_outcomes", [])
        if not isinstance(outcomes, list):
            outcomes = []
        improved_cnt = sum(1 for o in outcomes if isinstance(o, Mapping) and o.get("category") == "improved")
        harmful_cnt = sum(1 for o in outcomes if isinstance(o, Mapping) and o.get("category") == "harmful")
        rollback_cnt = sum(1 for o in outcomes if isinstance(o, Mapping) and o.get("rolled_back"))
        if raw.state.diagnostics.get("rollback") and rollback_cnt == 0:
            rollback_cnt = 1
        policy_knobs = raw.state.diagnostics.get("policy_knobs")
        if not isinstance(policy_knobs, Mapping):
            policy_knobs = {}
        return ResearchRunResult(
            proposal_id=proposal.id,
            label=proposal.id,
            variant=dict(proposal.variant),
            metric=safe_float(raw.state.metric(question.primary_metric)),
            status=raw.state.status,
            round_index=proposal.round_index,
            best_metric=safe_float(raw.state.best_metric),
            artifact_manifest=artifact_manifest_path(raw),
            metadata={
                "improved_outcomes": improved_cnt,
                "harmful_outcomes": harmful_cnt,
                "rollback_count": rollback_cnt,
                "policy_knobs": dict(policy_knobs),
            },
        )
    if isinstance(raw, Mapping):
        metric = primary_metric_value(raw, question.primary_metric)
        return ResearchRunResult(
            proposal_id=str(raw.get("proposal_id", proposal.id)),
            label=str(raw.get("label", proposal.id)),
            variant=dict(raw.get("variant", proposal.variant)),
            metric=safe_float(metric),
            status=str(raw.get("status", "completed")),
            round_index=int(raw.get("round_index", proposal.round_index)),
            best_metric=safe_float(raw.get("best_metric")),
            artifact_manifest=raw.get("artifact_manifest"),
            readiness_ready=raw.get("readiness_ready"),
            readiness_score=raw.get("readiness_score"),
            metadata=dict(raw.get("metadata", {})),
        )
    raise TypeError("Research runner must return ResearchRunResult, RuntimeResult, or a mapping.")
