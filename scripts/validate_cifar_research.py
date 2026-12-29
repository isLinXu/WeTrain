"""Run WeTrain's AutoResearchLoop on real CIFAR-10 trials, then test the selected schedule."""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from pathlib import Path
from statistics import mean

import torch
from validate_cifar_control import RATES, load, run

from wetrain import AutoResearchLoop, ResearchProposal, ResearchQuestion


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--refinement", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    refinement = json.loads(args.refinement.read_text())
    if refinement["phase"] != "refine" or refinement["epochs"] != 16:
        parser.error("Expected a 16-epoch validation refinement report")
    chosen = refinement["chosen_lr"]
    variants = [dict(arm="fixed", lr=lr) for lr in RATES]
    variants.extend(dict(arm=a, lr=chosen[a]) for a in ("cosine", "plateau", "ce_agent"))
    variants += [
        dict(arm="acc_agent", lr=chosen["ce_agent"], min_steps=refinement["min_steps"]),
        dict(arm="cifar_frozen", lr=chosen["ce_agent"], trace=refinement["trace"]),
    ]
    proposals = [
        ResearchProposal.from_variant(
            proposal_id=f"{v['arm']}-{v['lr']}",
            variant=v,
            hypothesis="The LR policy improves final validation accuracy.",
        )
        for v in variants
    ]
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    data = load(args.archive, False)
    dev_records, confirm_records = [], []
    with tempfile.TemporaryDirectory(prefix="wetrain-cifar-research-") as tmp:
        root = Path(tmp)

        def runner(proposal):
            trials = [run(data, root, seed=seed, **proposal.variant) for seed in (47, 53)]
            dev_records.extend(trials)
            return dict(status="completed", metric=mean(r["validation"][-1]["accuracy"] for r in trials))

        result = AutoResearchLoop(
            name="cifar-schedule-selection",
            initial_proposals=proposals,
            runner=runner,
            question=ResearchQuestion(
                text="Which LR policy maximizes final validation top-1 accuracy?",
                primary_metric="accuracy",
                direction="max",
            ),
        ).run()
        assert len(result.runs) == len(proposals) and all(r.status == "completed" for r in result.runs)
        selected = result.best_run.variant
        fixed = max((r for r in result.runs if r.variant["arm"] == "fixed"), key=lambda r: r.metric).variant
        native = max(
            (r for r in result.runs if r.variant["arm"] in ("cosine", "plateau")), key=lambda r: r.metric
        ).variant
        compare = []
        for variant in (selected, fixed, native):
            if variant not in compare:
                compare.append(variant)
        data = load(args.archive, True)
        for seed in (229, 233, 239, 241, 251, 257):
            confirm_records.extend(run(data, root, seed=seed, **variant) for variant in compare)
    report = dict(
        refinement_sha256=hashlib.sha256(args.refinement.read_bytes()).hexdigest(),
        research=result.to_dict(),
        selected=selected,
        fixed=fixed,
        native=native,
        development=dev_records,
        confirmation=confirm_records,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
