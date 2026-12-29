"""Bound, reversible changes to a native single-step optimizer."""

from __future__ import annotations

import math
from collections.abc import Iterator
from contextlib import contextmanager
from copy import deepcopy
from typing import Any

from wetrain.agents.base import AgentDecision
from wetrain.core.state import TrainingState
from wetrain.governance.policy import InterventionPolicy, InterventionTracker
from wetrain.ops.learning_rate import (
    capture_group_learning_rates,
    restore_group_learning_rates,
    set_group_learning_rate_values,
)


def _finite(value: Any) -> bool:
    import torch

    if isinstance(value, torch.Tensor):
        tensor = value.detach()
        if tensor.is_sparse:
            tensor = tensor.coalesce().values()
        elif tensor.layout != torch.strided:
            tensor = tensor.values()
        return bool(torch.isfinite(tensor).all().item())
    if isinstance(value, dict):
        return all(_finite(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return all(_finite(v) for v in value)
    return not isinstance(value, float) or math.isfinite(value)


class OptimizerSnapshot:
    """Save only native parameters and per-parameter state. Never replace param groups."""

    def __init__(self, optimizer: Any) -> None:
        self.optimizer = optimizer
        parameters = [p for group in optimizer.param_groups for p in group["params"]]
        if not self.valid(optimizer):
            raise FloatingPointError(
                "Cannot snapshot non-finite parameters or optimizer state. Load a clean checkpoint."
            )
        self.weights = [(p, p.detach().clone()) for p in parameters]
        self.state = deepcopy(optimizer.state, {id(p): p for p in parameters})

    @staticmethod
    def valid(optimizer: Any) -> bool:
        return all(_finite(group["params"]) for group in optimizer.param_groups) and _finite(optimizer.state)

    def restore(self) -> None:
        import torch

        with torch.no_grad():
            for param, value in self.weights:
                param.copy_(value)
        self.optimizer.state.clear()
        self.optimizer.state.update(self.state)
        self.optimizer.zero_grad(set_to_none=True)


class OptimizerMutationProvider:
    """Narrow LR authority. Review every group before writing any group."""

    def __init__(self, optimizer: Any, policy: InterventionPolicy) -> None:
        self.optimizer = optimizer
        self.policy = policy
        self.tracker = InterventionTracker()

    @contextmanager
    def scaled(self, step: int, factor: float) -> Iterator[tuple[float, float, str]]:
        groups = self.optimizer.param_groups
        before = capture_group_learning_rates(groups)
        if factor == 1:
            yield 1.0, before[0][2], ""
            return
        targets = []
        for _, _, lr in before:
            target = lr * factor
            if target != lr:
                proposal = AgentDecision("adjust_learning_rate", "gradient recovery", {"learning_rate": target})
                state = TrainingState(step=step, learning_rate=lr)
                review = self.policy.review(proposal, state, self.tracker)
                if not review.allowed:
                    yield 1.0, before[0][2], review.reason
                    return
            targets.append(target)
        set_group_learning_rate_values(groups, targets)
        try:
            if any(rate != target for (_, _, rate), target in zip(before, targets, strict=True)):
                self.tracker.record("adjust_learning_rate", step)
            applied = capture_group_learning_rates(groups)
            yield factor, applied[0][2], ""
        except BaseException:
            restore_group_learning_rates(before)
            raise
        else:
            # A native post-hook can advance a scheduler inside step(). Only
            # undo our own temporary rates, preserving later host assignments.
            restore_group_learning_rates(
                [
                    entry
                    for entry, (group, written, rate) in zip(before, applied, strict=True)
                    if group["lr"] is written and float(group["lr"]) == rate
                ]
            )
