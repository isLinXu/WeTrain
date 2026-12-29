"""Compare native AdamW with a pre-step veto and optional post-step rollback.

Run ``python examples/protect_pytorch.py`` with the pytorch extra installed.
Each CPU run fits a scalar weight to the target 2 using five optimizer attempts.
"""

from __future__ import annotations

from contextlib import nullcontext
from math import isfinite
from typing import Any

import torch

import wetrain

FAULT_STEP = 2
STEPS = 5


def _train(*, inject: bool, protect: bool, rollback: bool) -> tuple[dict[str, Any], Any]:
    weight = torch.nn.Parameter(torch.zeros(()))
    optimizer = torch.optim.AdamW([weight], lr=0.1)

    def corrupt_moment(opt, args, kwargs):
        # Use the loop counter because rollback can rewind AdamW's own step.
        if step == FAULT_STEP:
            opt.state[weight]["exp_avg"].fill_(float("inf"))

    if inject and rollback:
        optimizer.register_step_post_hook(corrupt_moment)

    scope = (
        wetrain.protect(optimizer, max_grad_norm=10.0, lr_factor=0.5, recovery_steps=2, rollback=rollback)
        if protect
        else nullcontext()
    )
    with scope as guard:
        for step in range(1, STEPS + 1):
            optimizer.zero_grad()
            loss = (weight - 2.0).square()
            loss.backward()
            if inject and not rollback and step == FAULT_STEP:
                weight.grad.fill_(float("nan"))
            optimizer.step()

    state = optimizer.state[weight]
    outcome = {
        "batches": STEPS,
        "global_step": STEPS,
        "optimizer_steps": int(state["step"]),
        "finite_weights": isfinite(weight.item()),
        "finite_optimizer": all(torch.isfinite(v).all().item() for v in state.values() if torch.is_tensor(v)),
    }
    return outcome, guard


def _compare(*, rollback: bool) -> dict[str, Any]:
    result: dict[str, Any] = {"framework": "pytorch", "fault_step": FAULT_STEP}
    for arm in ("clean", "baseline", "protected"):
        result[arm], guard = _train(inject=arm != "clean", protect=arm == "protected", rollback=rollback)
        if guard is not None:
            result["guard"] = guard.summary()
    return result


def run() -> dict[str, Any]:
    """Inject a NaN gradient before the second update in both fault runs."""
    return _compare(rollback=False)


def run_rollback() -> dict[str, Any]:
    """Corrupt AdamW's first moment after the second update in both fault runs."""
    return _compare(rollback=True)


def display(result: dict[str, Any], fault: str = "NaN gradient") -> None:
    print(f"PyTorch | {fault} at step {result['fault_step']} in both fault runs")
    print("Run          Batches   Loop attempts   AdamW steps   Weights finite   AdamW state finite")
    for name in ("clean", "baseline", "protected"):
        row = result[name]
        print(
            f"{name:<13}{row['batches']:<10}{row['global_step']:<16}{row['optimizer_steps']:<14}"
            f"{str(row['finite_weights']):<17}{row['finite_optimizer']}"
        )
    history = result["guard"]["history"]
    for event in history:
        if event["status"] != "committed":
            print(f"Step {event['step']} {event['status']} ({event['reason']})")
    print("LR scale after fault", [event["lr_scale"] for event in history if event["step"] > FAULT_STEP])


if __name__ == "__main__":
    display(run())
    print()
    display(run_rollback(), "Inf in AdamW exp_avg (rollback=True for protected)")
