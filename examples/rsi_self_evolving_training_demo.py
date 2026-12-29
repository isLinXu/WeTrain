"""RSI dual-loop self-evolving training demo.

Demonstrates how WeTrain couples:
1. Inner loop: Governed AdaptiveLRAgent + AgentPolicyAdapter + RollbackGuard + OutcomeEvaluator
2. Outer loop: AutoResearchLoop + ContextualMemoryRetriever + MemoryGuidedProposalGenerator

Across rounds, the system learns from early rollback/harmful outcomes and
automatically evolves both the initial learning rate and agent policy knobs
(patience, reduce_factor), achieving faster convergence with zero rollbacks.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import tempfile

from wetrain import (
    AdaptiveLRAgent,
    AgentPolicyAdapter,
    AutoResearchLoop,
    ContextualMemoryRetriever,
    Experiment,
    ExperimentMemory,
    InterventionPolicy,
    MemoryAgent,
    MemoryGuidedProposalGenerator,
    ResearchProposal,
    ResearchQuestion,
    RSISafetyGuard,
)


def run_rsi_demo(root: Path) -> dict[str, object]:
    shared_memory = ExperimentMemory(root / "shared_rsi_memory.jsonl")
    retriever = ContextualMemoryRetriever(shared_memory, metric="loss")

    question = ResearchQuestion(
        text="Which learning rate and agent policy configuration converges fastest without divergence?",
        primary_metric="loss",
        direction="min",
        target=0.04,
        selection_metric="best_metric",
    )

    initial_proposals = [
        ResearchProposal.from_variant(
            proposal_id="round0-aggressive",
            variant={"learning_rate": 0.35, "patience": 1, "reduce_factor": 0.25},
            hypothesis="Start with an aggressive learning rate and fast decay.",
            priority=0.8,
        )
    ]

    def runner(proposal: ResearchProposal):
        lr0 = float(proposal.variant.get("learning_rate", 0.1))
        patience = int(proposal.variant.get("patience", 2))
        reduce_factor = float(proposal.variant.get("reduce_factor", 0.5))

        lr_agent = AdaptiveLRAgent(patience=patience, reduce_factor=reduce_factor, min_delta=1e-4)
        policy_adapter = AgentPolicyAdapter(lr_agent, learning_rate=0.1)

        exp = (
            Experiment(f"rsi-{proposal.id}")
            .artifacts(root / proposal.id)
            .optimizer("sgd", learning_rate=lr0)
            .goal(primary_metric="loss", direction="min", target=0.04, max_steps=16)
            .interventions(
                InterventionPolicy.learning_rate(
                    max_calls=6,
                    cooldown_steps=1,
                    min_lr=1e-4,
                    max_lr=0.5,
                )
            )
            .rollback(
                monitor_metric="loss",
                window_steps=2,
                max_regression=0.15,
                magnitude_guard_factor=5.0,
            )
            .rsi_safety(max_consecutive_improvements=10, max_improvement_rate=2.0)
            .agent(lr_agent)
            .agent(MemoryAgent())
        )
        bridge = exp.bridge()
        bridge.memory = shared_memory

        loss = 1.0
        for step in range(1, 17):
            current_lr = float(bridge.graph.get("optimizer").config.get("learning_rate", lr0))
            # Synthetic stiff landscape: overly high LR (>0.28) spikes loss; moderate LR (~0.08-0.22) decays smoothly.
            if current_lr > 0.28:
                loss = loss * (1.0 + 0.6 * (current_lr - 0.25))
            else:
                optimal_efficiency = max(0.02, 1.0 - abs(current_lr - 0.12) * 3.5)
                loss = max(0.01, loss * (1.0 - 0.18 * optimal_efficiency))

            res = bridge.observe_step(
                step=step,
                metrics={"loss": loss},
                optimization={"learning_rate": current_lr},
                runtime={"max_steps": 16},
            )
            if res.should_stop:
                break

        final = bridge.finish()
        # finish_result() now persists adapter knobs into state.diagnostics["policy_knobs"],
        # which coerce_run_result forwards to metadata for the outer loop.
        final.state.diagnostics["adapted_knobs"] = policy_adapter.snapshot_knobs()
        return final

    loop = AutoResearchLoop(
        name="rsi-self-evolving-demo",
        question=question,
        initial_proposals=initial_proposals,
        proposal_generator=MemoryGuidedProposalGenerator(),
        runner=runner,
        max_rounds=3,
        max_proposals_per_round=2,
        memory_retriever=retriever,
        output_dir=root / "research",
    )
    report = loop.run()
    safety = RSISafetyGuard().check(shared_memory.outcomes())
    return {
        "rounds_completed": report.rounds_completed,
        "best_proposal_id": report.finding.best_proposal_id,
        "best_metric": report.finding.best_metric,
        "total_runs": len(report.runs),
        "outcomes_recorded": len(shared_memory.outcomes()),
        "rsi_safety_allowed": safety.allowed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=None, help="Artifact directory")
    args = parser.parse_args()

    if args.root is not None:
        summary = run_rsi_demo(args.root)
    else:
        with tempfile.TemporaryDirectory(prefix="wetrain-rsi-") as tmp:
            summary = run_rsi_demo(Path(tmp))
    print("RSI Self-Evolving Summary:", summary)


if __name__ == "__main__":
    main()
