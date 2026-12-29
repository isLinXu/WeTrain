"""Offline, deterministic comparison of three responses to a corrupted label."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from typing import TypedDict

from ..governance import PreCommitGate, PreCommitGatePolicy

STEPS = 24
FAULT_STEP = 8
MODES = ("unguarded", "weights_only", "pre_commit")


@dataclass(frozen=True)
class _AdamW:
    """One scalar parameter with AdamW defaults except for the learning rate."""

    weight: float = 0.0
    first: float = 0.0
    second: float = 0.0
    updates: int = 0

    def step(self, grad: float) -> _AdamW:
        t = self.updates + 1
        m = 0.9 * self.first + 0.1 * grad
        v = 0.999 * self.second + 0.001 * grad**2
        direction = (m / (1 - 0.9**t)) / (math.sqrt(v / (1 - 0.999**t)) + 1e-8)
        return _AdamW(self.weight * (1 - 0.1 * 0.01) - 0.1 * direction, m, v, t)


class _Intervention(TypedDict):
    step: int
    triggers: list[str]


class _Run(TypedDict):
    mode: str
    updates: int
    weight: float
    mse: float
    weights: list[float]
    probe: dict[str, float | bool]
    interventions: list[_Intervention]


def _run(mode: str, clean: bool, limit: float) -> _Run:
    state = _AdamW()
    weights = [state.weight]
    gate = PreCommitGate(PreCommitGatePolicy(max_grad_norm=limit))
    interventions: list[_Intervention] = []
    probe: dict[str, float | bool] = {}
    for step in range(1, STEPS + 1):
        # Fit y = 2x by minimizing (w*x - y)^2. Only the data generator knows the fault.
        x = (-1.0, 1.0)[step % 2]
        y = (-50.0 if step == FAULT_STEP and not clean else 2.0) * x
        grad = 2 * (state.weight * x - y) * x
        before = state
        if mode == "unguarded":
            state = state.step(grad)
        else:
            # Same detector in both arms. Only the time of intervention changes.
            if mode == "weights_only":
                state = state.step(grad)
            decision = gate.evaluate(step=step, metrics={"grad_norm": abs(grad)})
            if decision.commit:
                if mode == "pre_commit":
                    state = state.step(grad)
            else:
                if mode == "weights_only":
                    state = _AdamW(before.weight, state.first, state.second, state.updates)
                interventions.append({"step": step, "triggers": decision.triggers})
        weights.append(state.weight)
        if step == FAULT_STEP:
            probe = {
                "gradient_norm": abs(grad),
                "weight_preserved": before.weight == state.weight,
                "optimizer_preserved": before == state,
                "first_moment_before": before.first,
                "first_moment_after": state.first,
            }
    mse = sum((state.weight * x - 2 * x) ** 2 for x in (-1.5, -0.5, 0.5, 1.5)) / 4
    return _Run(
        mode=mode,
        updates=state.updates,
        weight=state.weight,
        mse=mse,
        weights=weights,
        probe=probe,
        interventions=interventions,
    )


def handle_safety(args: argparse.Namespace) -> int:
    limit = args.max_grad_norm
    if not math.isfinite(limit) or limit <= 0:
        raise SystemExit("--max-grad-norm must be finite and positive")
    runs = [_run(mode, args.clean, limit) for mode in MODES]
    if args.json:
        print(
            json.dumps(
                dict(
                    steps=STEPS,
                    fault_step=None if args.clean else FAULT_STEP,
                    probe_step=FAULT_STEP,
                    max_grad_norm=limit,
                    runs=runs,
                ),
                allow_nan=False,
            )
        )
        return 0

    print(f"Training Safety | CPU | scalar AdamW | y = 2x | {STEPS} steps")
    print("Clean data" if args.clean else f"Step {FAULT_STEP}: label changed from 2x to -50x")
    print(f"Gradient norm limit: {limit:g}  |  Validation MSE: lower is better\n")
    print(f"Strategy           Updates   Final w   Val. MSE   First moment at step {FAULT_STEP}")
    for label, row in zip(("No protection", "Weights only", "WeTrain veto"), runs, strict=True):
        p = row["probe"]
        print(
            f"{label:<18} {row['updates']:>7} {row['weight']:>9.4f} {row['mse']:>10.6f}"
            f"   {p['first_moment_before']:>7.3f} -> {p['first_moment_after']:>7.3f}"
        )
    rejected = runs[-1]["interventions"]
    print(f"\nWeTrain vetoes: {len(rejected)}")
    for event in rejected:
        print(f"  Step {event['step']}: {', '.join(event['triggers'])}")
    if any(e["step"] == FAULT_STEP for e in rejected) and not args.clean:
        print("The veto preserved the weight, both moments and the optimizer step counter.")
    elif not args.clean:
        print("The corrupted update passed the threshold.")
    if any(args.clean or e["step"] != FAULT_STEP for e in rejected):
        print("Warning: the gate blocked healthy data. Review the threshold.")
    print("Synthetic regression, not a hardware benchmark. Try --clean or --json.")
    return 0
