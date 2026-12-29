from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass, field
from itertools import product
from typing import Any, cast

from ..core.runtime import RuntimeResult
from ..memory import MemoryGraph, MemoryGraphEdge, MemoryGraphNode
from ..orchestration.planner import AgentProposal
from .specs import TorchExecutionSpec


@dataclass(slots=True)
class SearchSpace:
    optimizer_lrs: list[float] = field(default_factory=list)
    scheduler_gammas: list[float] = field(default_factory=list)
    scheduler_eta_mins: list[float] = field(default_factory=list)

    def variants(self) -> list[dict[str, Any]]:
        lr_values: list[float | None] = cast(list[float | None], self.optimizer_lrs or [None])
        gamma_values: list[float | None] = cast(list[float | None], self.scheduler_gammas or [None])
        eta_min_values: list[float | None] = cast(list[float | None], self.scheduler_eta_mins or [None])
        variants: list[dict[str, Any]] = []
        for lr, gamma, eta_min in product(lr_values, gamma_values, eta_min_values):
            variant: dict[str, Any] = {}
            if lr is not None:
                variant["optimizer.lr"] = lr
            if gamma is not None:
                variant["scheduler.gamma"] = gamma
            if eta_min is not None:
                variant["scheduler.eta_min"] = eta_min
            variants.append(variant)
        return variants


@dataclass(slots=True)
class SearchRunResult:
    label: str
    variant: dict[str, Any]
    result: RuntimeResult
    metric: float | None
    round_index: int = 0
    proposal_agent: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "variant": dict(self.variant),
            "metric": self.metric,
            "round_index": self.round_index,
            "proposal_agent": self.proposal_agent,
            "status": self.result.state.status,
            "experiment": self.result.graph.snapshot().get("experiment", {}).get("config", {}),
        }


@dataclass(slots=True)
class SearchResult:
    metric: str
    direction: str
    runs: list[SearchRunResult]
    proposals: list["SearchProposal"] = field(default_factory=list)

    @property
    def best(self) -> SearchRunResult | None:
        candidates = [run for run in self.runs if run.metric is not None]
        if not candidates:
            return None
        return sorted(candidates, key=lambda run: run.metric or 0.0, reverse=self.direction == "max")[0]

    def to_dict(self) -> dict[str, Any]:
        best = self.best
        return {
            "metric": self.metric,
            "direction": self.direction,
            "best": best.to_dict() if best is not None else None,
            "runs": [run.to_dict() for run in self.runs],
            "proposals": [proposal.to_dict() for proposal in self.proposals],
        }

    def memory_graph(self, experiment_name: str = "search") -> MemoryGraph:
        nodes: list[MemoryGraphNode] = [
            MemoryGraphNode(
                id=f"search:{experiment_name}",
                kind="search",
                attributes={
                    "experiment": experiment_name,
                    "metric": self.metric,
                    "direction": self.direction,
                    "run_count": len(self.runs),
                },
            )
        ]
        edges: list[MemoryGraphEdge] = []
        best = self.best
        best_id = f"search:{experiment_name}:best" if best is not None else None
        for run in self.runs:
            run_id = f"search:{experiment_name}:run:{run.label}"
            nodes.append(
                MemoryGraphNode(
                    id=run_id,
                    kind="search_run",
                    attributes={
                        "label": run.label,
                        "metric": run.metric,
                        "status": run.result.state.status,
                        "round_index": run.round_index,
                        "proposal_agent": run.proposal_agent,
                    },
                )
            )
            variant_id = f"{run_id}:variant"
            nodes.append(
                MemoryGraphNode(
                    id=variant_id,
                    kind="search_variant",
                    attributes=dict(run.variant),
                )
            )
            edges.append(MemoryGraphEdge(source=f"search:{experiment_name}", target=run_id, relation="has_run"))
            edges.append(MemoryGraphEdge(source=run_id, target=variant_id, relation="used_variant"))
            if best is not None and run.label == best.label:
                edges.append(MemoryGraphEdge(source=f"search:{experiment_name}", target=run_id, relation="best_run"))
        for index, proposal in enumerate(self.proposals):
            proposal_id = f"search:{experiment_name}:proposal:{index}"
            nodes.append(
                MemoryGraphNode(
                    id=proposal_id,
                    kind="search_proposal",
                    attributes={
                        "agent": proposal.agent,
                        "action": proposal.action,
                        "reason": proposal.reason,
                        "risk": proposal.risk,
                        "priority": proposal.priority,
                        "approval_required": proposal.approval_required,
                        "approved": proposal.approved,
                        "round_index": proposal.round_index,
                    },
                )
            )
            variant_id = f"{proposal_id}:variant"
            nodes.append(
                MemoryGraphNode(
                    id=variant_id,
                    kind="search_variant",
                    attributes=dict(proposal.variant),
                )
            )
            edges.append(MemoryGraphEdge(source=f"search:{experiment_name}", target=proposal_id, relation="proposed_run"))
            edges.append(MemoryGraphEdge(source=proposal_id, target=variant_id, relation="proposed_variant"))
        if best is not None and best_id is not None:
            nodes.append(
                MemoryGraphNode(
                    id=best_id,
                    kind="search_best",
                    attributes={
                        "label": best.label,
                        "metric": best.metric,
                        "variant": dict(best.variant),
                    },
                )
            )
            edges.append(MemoryGraphEdge(source=f"search:{experiment_name}", target=best_id, relation="selected_best"))
        return MemoryGraph(nodes=nodes, edges=edges)


@dataclass(slots=True)
class SearchProposal:
    agent: str
    variant: dict[str, Any]
    reason: str
    priority: float = 0.5
    action: str = "run_search_variant"
    risk: str = "medium"
    approval_required: bool = False
    approved: bool | None = None
    round_index: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_agent_proposal(self) -> AgentProposal:
        return AgentProposal(
            agent=self.agent,
            action=self.action,
            priority=self.priority,
            reason=self.reason,
            risk=self.risk,
            approval_required=self.approval_required,
            approved=self.approved,
            metadata={
                **dict(self.metadata),
                "variant": dict(self.variant),
                "round_index": self.round_index,
            },
        )

    @classmethod
    def from_agent_proposal(
        cls,
        proposal: AgentProposal,
        *,
        variant: dict[str, Any],
        round_index: int,
    ) -> "SearchProposal":
        return cls(
            agent=proposal.agent,
            variant=dict(variant),
            reason=proposal.reason,
            priority=proposal.priority,
            action=proposal.action,
            risk=proposal.risk,
            approval_required=proposal.approval_required,
            approved=proposal.approved,
            round_index=round_index,
            metadata=dict(proposal.metadata),
        )


@dataclass(slots=True)
class AdaptiveSearchConfig:
    rounds: int = 2
    lr_factors: list[float] = field(default_factory=lambda: [0.5, 1.5])
    gamma_offsets: list[float] = field(default_factory=lambda: [-0.1, 0.1])
    min_lr: float = 1e-6
    max_lr: float = 10.0
    min_gamma: float = 0.01
    max_gamma: float = 0.99


def apply_variant(spec: TorchExecutionSpec, variant: dict[str, Any], label: str) -> TorchExecutionSpec:
    candidate = TorchExecutionSpec.from_dict(deepcopy(spec.to_dict()))
    candidate.experiment_name = f"{spec.experiment_name}-{label}"
    if "optimizer.lr" in variant:
        candidate.optimizer.init_kwargs["lr"] = variant["optimizer.lr"]
    if "scheduler.gamma" in variant and candidate.scheduler is not None:
        candidate.scheduler.init_kwargs["gamma"] = variant["scheduler.gamma"]
    if "scheduler.eta_min" in variant and candidate.scheduler is not None:
        candidate.scheduler.init_kwargs["eta_min"] = variant["scheduler.eta_min"]
    return candidate


def run_spec_search(
    spec: TorchExecutionSpec,
    search_space: SearchSpace,
    *,
    metric: str,
    direction: str = "min",
) -> SearchResult:
    from .spec_runner import run_spec

    runs: list[SearchRunResult] = []
    for index, variant in enumerate(search_space.variants()):
        label = f"variant{index}"
        candidate = apply_variant(spec, variant, label)
        result = run_spec(candidate)
        runs.append(
            SearchRunResult(
                label=label,
                variant=variant,
                result=result,
                metric=result.state.metric(metric),
                round_index=0,
            )
        )
    return SearchResult(metric=metric, direction=direction, runs=runs)


def propose_adaptive_variants(
    spec: TorchExecutionSpec,
    search: SearchResult,
    *,
    config: AdaptiveSearchConfig | None = None,
) -> list[SearchProposal]:
    active_config = config or AdaptiveSearchConfig()
    best = search.best
    if best is None:
        return []

    proposals: list[SearchProposal] = []
    base_lr = float(best.variant.get("optimizer.lr", spec.optimizer.init_kwargs.get("lr", 0.001)))
    for factor in active_config.lr_factors:
        lr = min(active_config.max_lr, max(active_config.min_lr, base_lr * factor))
        if lr != base_lr:
            proposals.append(
                SearchProposal(
                    agent="adaptive-lr-search-agent",
                    variant={**best.variant, "optimizer.lr": lr},
                    reason=f"explore learning rate around best run {best.label}",
                    priority=0.8,
                    risk="medium",
                    metadata={"source_best": best.label, "search_dimension": "optimizer.lr"},
                )
            )

    if spec.scheduler is not None and "gamma" in spec.scheduler.init_kwargs:
        base_gamma = float(best.variant.get("scheduler.gamma", spec.scheduler.init_kwargs["gamma"]))
        for offset in active_config.gamma_offsets:
            gamma = min(active_config.max_gamma, max(active_config.min_gamma, base_gamma + offset))
            if gamma != base_gamma:
                proposals.append(
                    SearchProposal(
                        agent="scheduler-search-agent",
                        variant={**best.variant, "scheduler.gamma": gamma},
                        reason=f"explore scheduler gamma around best run {best.label}",
                        priority=0.65,
                        risk="high",
                        metadata={"source_best": best.label, "search_dimension": "scheduler.gamma"},
                    )
                )
    return _dedupe_proposals(proposals, existing_variants=[run.variant for run in search.runs])


def review_search_proposals(
    proposals: list[SearchProposal],
    supervisor: Any | None,
    *,
    round_index: int,
) -> list[SearchProposal]:
    reviewed: list[SearchProposal] = []
    for proposal in proposals:
        proposal.round_index = round_index
        if supervisor is None or not hasattr(supervisor, "review_proposal"):
            reviewed.append(proposal)
            continue
        agent_proposal = proposal.to_agent_proposal()
        approved, approval_required = supervisor.review_proposal(agent_proposal)
        agent_proposal.approved = approved
        agent_proposal.approval_required = approval_required
        reviewed.append(
            SearchProposal.from_agent_proposal(
                agent_proposal,
                variant=proposal.variant,
                round_index=round_index,
            )
        )
    return reviewed


def run_adaptive_spec_search(
    spec: TorchExecutionSpec,
    search_space: SearchSpace,
    *,
    metric: str,
    direction: str = "min",
    config: AdaptiveSearchConfig | None = None,
    supervisor: Any | None = None,
) -> SearchResult:
    from .spec_runner import run_spec

    active_config = config or AdaptiveSearchConfig()
    runs = list(run_spec_search(spec, search_space, metric=metric, direction=direction).runs)
    proposal_history: list[SearchProposal] = []
    search = SearchResult(metric=metric, direction=direction, runs=runs, proposals=proposal_history)
    for round_index in range(1, active_config.rounds):
        proposals = propose_adaptive_variants(spec, search, config=active_config)
        if not proposals:
            break
        reviewed_proposals = review_search_proposals(proposals, supervisor, round_index=round_index)
        proposal_history.extend(reviewed_proposals)
        for index, proposal in enumerate(reviewed_proposals):
            if proposal.approved is False:
                continue
            label = f"round{round_index}-variant{index}"
            candidate = apply_variant(spec, proposal.variant, label)
            result = run_spec(candidate)
            runs.append(
                SearchRunResult(
                    label=label,
                    variant=proposal.variant,
                    result=result,
                    metric=result.state.metric(metric),
                    round_index=round_index,
                    proposal_agent=proposal.agent,
                )
            )
        search = SearchResult(metric=metric, direction=direction, runs=runs, proposals=proposal_history)
    return search


def _dedupe_proposals(
    proposals: list[SearchProposal],
    *,
    existing_variants: list[dict[str, Any]],
) -> list[SearchProposal]:
    seen = {_variant_key(variant) for variant in existing_variants}
    deduped: list[SearchProposal] = []
    for proposal in sorted(proposals, key=lambda item: item.priority, reverse=True):
        key = _variant_key(proposal.variant)
        if key in seen:
            continue
        seen.add(key)
        deduped.append(proposal)
    return deduped


def _variant_key(variant: dict[str, Any]) -> tuple[tuple[str, Any], ...]:
    return tuple(sorted(variant.items()))
