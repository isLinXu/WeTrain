from __future__ import annotations

import json
from pathlib import Path

from wetrain import (
    AutoResearchLoop,
    Experiment,
    MemoryAgent,
    ReportAgent,
    ResearchContext,
    ResearchProposal,
    ResearchQuestion,
    make_grid_research_proposals,
)


def build() -> AutoResearchLoop:
    question = ResearchQuestion(
        text="Which learning rate gives the best deterministic bridge loss?",
        primary_metric="loss",
        direction="min",
        target=0.02,
        tags=["demo", "bridge", "learning-rate"],
    )
    initial = make_grid_research_proposals(
        {"learning_rate": [0.2, 0.1, 0.05]},
        hypothesis="Learning-rate choice materially changes the final bridge loss.",
        id_prefix="lr",
        rationale="Start with a small coarse local grid.",
        priority=0.7,
    )

    def propose_next(context: ResearchContext) -> list[ResearchProposal]:
        if context.best_run is None:
            return []
        base_lr = float(context.best_run.variant["learning_rate"])
        candidates = [max(1e-4, base_lr * 0.5), min(0.5, base_lr * 1.5)]
        return [
            ResearchProposal.from_variant(
                proposal_id=f"round{context.round_index}-lr-{index}",
                variant={"learning_rate": lr},
                hypothesis="A local neighborhood around the current best learning rate may improve loss.",
                rationale=f"Explore around previous best learning_rate={base_lr}.",
                priority=0.8 - (index * 0.05),
            )
            for index, lr in enumerate(candidates)
        ]

    return AutoResearchLoop(
        name="auto-research-demo",
        question=question,
        initial_proposals=initial,
        proposal_generator=propose_next,
        runner=_run_learning_rate_trial,
        max_rounds=2,
        max_proposals_per_round=3,
        output_dir=Path("artifacts") / "auto-research-demo",
    )


def _run_learning_rate_trial(proposal: ResearchProposal):
    lr = float(proposal.variant["learning_rate"])
    experiment = (
        Experiment(f"auto-research-demo-{proposal.id}")
        .model("synthetic_model", value=1.0)
        .optimizer("sgd", learning_rate=lr)
        .goal(primary_metric="loss", direction="min", target=0.02, max_steps=20)
        .agent(MemoryAgent())
        .agent(ReportAgent())
        .state_history(max_points=20)
        .timeline(max_events=80)
        .artifacts("artifacts")
    )
    bridge = experiment.bridge()

    value = 1.0
    target_lr = 0.05
    for step in range(1, bridge.goal.max_steps + 1):
        active_lr = float(bridge.learning_rate() or lr)
        value = max(0.0, value - (active_lr * 0.06))
        lr_penalty = abs(active_lr - target_lr) * 0.35
        loss = (1.0 / (step + 2.0)) + (value * 0.01) + lr_penalty
        result = bridge.observe_step(
            step=step,
            metrics={"loss": loss},
            optimization={"learning_rate": active_lr},
            diagnostics={"research_proposal": proposal.id},
        )
        if result.should_stop:
            break
    return bridge.finish()


if __name__ == "__main__":
    report = build().run()
    print(json.dumps(report.to_dict(), indent=2, sort_keys=True))
