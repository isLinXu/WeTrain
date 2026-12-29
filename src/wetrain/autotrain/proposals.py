from __future__ import annotations

from ..research import ResearchContext, ResearchProposal
from .types import TorchAutoTrainConfig


def initial_lr_proposals(config: TorchAutoTrainConfig) -> list[ResearchProposal]:
    proposals = []
    for index, lr in enumerate(config.candidate_learning_rates):
        proposals.append(
            ResearchProposal.from_variant(
                proposal_id=f"lr-{index}",
                variant={"learning_rate": float(lr)},
                hypothesis="Learning rate controls convergence speed and stability.",
                rationale="initial AutoTrain learning-rate candidate",
                priority=1.0 - index * 0.01,
            )
        )
    return proposals


def adaptive_lr_proposals(context: ResearchContext, config: TorchAutoTrainConfig) -> list[ResearchProposal]:
    if context.best_run is None:
        return []
    base_lr = float(context.best_run.variant["learning_rate"])
    proposals: list[ResearchProposal] = []
    for index, factor in enumerate(config.adaptive_lr_factors):
        next_lr = base_lr * float(factor)
        if next_lr <= 0:
            continue
        proposals.append(
            ResearchProposal.from_variant(
                proposal_id=f"lr-r{context.round_index}-{index}",
                variant={"learning_rate": next_lr},
                hypothesis="A local learning-rate refinement may improve the best candidate.",
                rationale=f"refine around lr={base_lr} with factor={factor}",
                priority=0.8 - index * 0.01,
                round_index=context.round_index,
            )
        )
    return proposals
