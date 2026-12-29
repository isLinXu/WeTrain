"""Record a real AdamW run on CPU, then test a rule without rerunning training."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

import wetrain
from wetrain.governance import FlightReplayer, PreCommitGatePolicy


def run(log_path: Path) -> dict:
    weight = torch.nn.Parameter(torch.zeros(()))
    optimizer = torch.optim.AdamW([weight], lr=0.1)
    with wetrain.attach(optimizer, log_path=log_path) as monitor:
        for step in range(1, 25):
            optimizer.zero_grad()
            target = -50.0 if step == 8 else 2.0
            loss = (weight - target).square()
            loss.backward()
            optimizer.step()

    report = FlightReplayer().replay(
        log_path, candidate_policy=PreCommitGatePolicy(max_grad_norm=6), require_metrics=True
    )
    return {
        "framework": monitor.framework,
        "updates": monitor.steps,
        "final_weight": round(weight.item(), 4),
        "would_skip": [row.step for row in report.step_outcomes if not row.candidate_committed],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log-path", type=Path, help="Keep observations in a fresh JSONL file for CLI replay.")
    args = parser.parse_args()
    try:
        if args.log_path:
            print(run(args.log_path))
        else:
            with TemporaryDirectory() as folder:
                print(run(Path(folder) / "run.wtflight.jsonl"))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
