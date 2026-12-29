"""4-way Backend Conformance & RL Guard Verification Suite for PyTRIO integration.

Proves four core WeTrain control-plane invariants on PyTRIO without requiring
network access or API keys:
1. Observe-only parity: ``apply_learning_rate=False`` introduces zero side effects
   vs a bare native PyTRIO loop (bit-exact weights & losses).
2. Manual-vs-Agent control parity: an Agent-driven LR schedule yields bit-exact
   identical weights & losses to a native PyTRIO loop manually fed the same LRs.
3. RL Guard & Governance enforcement: ``KLDivergenceGuard`` reacts to KL spikes
   (``dpo/kl_penalty > max_kl``), reduces LR within ``InterventionPolicy`` bounds,
   and keeps KL bounded vs an unguarded baseline.
4. Async joint checkpoint recovery: uninterrupted 6-step run == step-3 interrupted
   run restored via ``save_state_and_publish_async`` + ``restore_state_async``.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from wetrain import (
    Experiment,
    InterventionPolicy,
    KLDivergenceGuard,
    PlateauLRDecayAgent,
)
from wetrain.integrations import PyTRIOAdamParams, build_pytrio_adapter


@dataclass
class _SimFuture:
    payload: Any

    def result(self) -> Any:
        return self.payload

    def __await__(self) -> Any:
        async def _inner() -> Any:
            return self.payload

        return _inner().__await__()


@dataclass
class _SimSaveResult:
    path: str


class _DeterministicPyTRIOServer:
    """Deterministic local stand-in for PyTRIO remote cluster with explicit state."""

    def __init__(self, *, init_weight: float = 1.0) -> None:
        self.weight = init_weight
        self.momentum = 0.0
        self.step_count = 0
        self.snapshots: dict[str, tuple[float, float, int]] = {}
        self.consumed_lrs: list[float] = []
        self.losses: list[float] = []
        self.kls: list[float] = []

    def forward_backward(self, target: float = 0.0) -> _SimFuture:
        err = self.weight - target
        loss = 0.5 * err * err
        # KL grows quadratically with deviation from ref weight (1.0) + step-size overshoot.
        kl = 0.4 * (self.weight - 1.0) ** 2
        self._last_grad = err
        self.losses.append(loss)
        self.kls.append(kl)
        return _SimFuture({"metrics": {"loss": loss, "dpo/kl_penalty": kl}})

    def optim_step(self, adam_params: Any) -> _SimFuture:
        lr = float(adam_params.learning_rate)
        self.consumed_lrs.append(lr)
        # Deterministic momentum-like update sensitive to LR.
        self.momentum = 0.5 * self.momentum + self._last_grad
        self.weight = self.weight - lr * self.momentum
        self.step_count += 1
        return _SimFuture({"metrics": {"optim_ok": 1.0}})

    async def save_state_async(self, name: str) -> _SimFuture:
        path = f"trio://sim-conformance/{name}"
        self.snapshots[path] = (self.weight, self.momentum, self.step_count)
        return _SimFuture(_SimSaveResult(path=path))

    async def load_state_with_optimizer_async(self, path: str) -> _SimFuture:
        w, m, s = self.snapshots[path]
        self.weight, self.momentum, self.step_count = w, m, s
        return _SimFuture({"restored": path})


def test_pytrio_observe_only_zero_side_effects(tmp_path: Path) -> None:
    native = _DeterministicPyTRIOServer(init_weight=1.0)
    fixed = PyTRIOAdamParams(learning_rate=0.2)
    for _ in range(1, 7):
        native.forward_backward(target=0.0).result()
        native.optim_step(fixed).result()

    observed = _DeterministicPyTRIOServer(init_weight=1.0)
    exp = (
        Experiment("pytrio-observe-only", artifact_dir=tmp_path, enable_checkpoints=False)
        .model("sim-lora")
        .optimizer("adamw", learning_rate=0.2)
        .goal(primary_metric="loss", direction="min", target=0.0, max_steps=10)
    )
    adapter = build_pytrio_adapter(exp.bridge(), learning_rate=0.2, apply_learning_rate=False)
    for step in range(1, 7):
        fwdbwd = observed.forward_backward(target=0.0)
        optim = observed.optim_step(adapter.current_adam_params())
        adapter.report_pytrio_step(fwdbwd, optim, step=step)
    adapter.finish()

    assert observed.consumed_lrs == native.consumed_lrs
    assert observed.losses == native.losses
    assert observed.weight == native.weight


def test_pytrio_agent_control_matches_manual_lr_reference(tmp_path: Path) -> None:
    # 1. Agent-controlled run with PlateauLRDecayAgent
    agent_srv = _DeterministicPyTRIOServer(init_weight=1.0)
    exp = (
        Experiment("pytrio-agent-parity", artifact_dir=tmp_path, enable_checkpoints=False)
        .model("sim-lora")
        .optimizer("adamw", learning_rate=0.2)
        .goal(primary_metric="loss", direction="min", target=0.0, max_steps=10)
        .interventions(InterventionPolicy.learning_rate(max_calls=5, cooldown_steps=0, min_lr=0.01, max_lr=1.0))
        .agent(PlateauLRDecayAgent(metric="loss", patience=2, factor=0.5, min_lr=0.01, cooldown_steps=0))
    )
    adapter = build_pytrio_adapter(exp.bridge(), learning_rate=0.2)
    # Feed flat target so loss plateaus after step 1 -> agent cuts LR.
    for step in range(1, 7):
        fwdbwd = agent_srv.forward_backward(target=agent_srv.weight + 0.5)
        optim = agent_srv.optim_step(adapter.current_adam_params())
        adapter.report_pytrio_step(fwdbwd, optim, step=step)
    adapter.finish()

    assert len(set(agent_srv.consumed_lrs)) >= 2, "Agent must have actively changed LR"

    # 2. Manual reference fed the exact same LR sequence
    manual_srv = _DeterministicPyTRIOServer(init_weight=1.0)
    for lr in agent_srv.consumed_lrs:
        manual_srv.forward_backward(target=manual_srv.weight + 0.5).result()
        manual_srv.optim_step(PyTRIOAdamParams(learning_rate=lr)).result()

    assert agent_srv.losses == manual_srv.losses
    assert agent_srv.weight == manual_srv.weight


def test_pytrio_kl_guard_prevents_drift_and_policy_enforces_bounds(tmp_path: Path) -> None:
    # Arm A: unguarded unstable LR=2.2 -> diverges and explodes KL & loss
    bare = _DeterministicPyTRIOServer(init_weight=1.0)
    for _ in range(8):
        bare.forward_backward(target=0.0).result()
        bare.optim_step(PyTRIOAdamParams(learning_rate=2.2)).result()

    # Arm B: WeTrain KLDivergenceGuard + InterventionPolicy bounds
    guarded = _DeterministicPyTRIOServer(init_weight=1.0)
    exp = (
        Experiment("pytrio-kl-guard", artifact_dir=tmp_path, enable_checkpoints=False)
        .model("sim-lora")
        .optimizer("adamw", learning_rate=2.2)
        .goal(primary_metric="loss", direction="min", target=0.0, max_steps=10)
        .interventions(InterventionPolicy.learning_rate(max_calls=4, cooldown_steps=0, min_lr=0.05, max_lr=3.0))
        .agent(KLDivergenceGuard(max_kl=0.15, metric="dpo/kl_penalty", reduce_factor=0.5, min_lr=0.05, cooldown_steps=0))
    )
    adapter = build_pytrio_adapter(exp.bridge(), learning_rate=2.2)
    for step in range(1, 9):
        fwdbwd = guarded.forward_backward(target=0.0)
        optim = guarded.optim_step(adapter.current_adam_params())
        adapter.report_pytrio_step(fwdbwd, optim, step=step)
    interventions = dict(adapter.bridge.intervention_tracker.counts)
    adapter.finish()

    assert interventions.get("adjust_learning_rate", 0) >= 1
    assert interventions["adjust_learning_rate"] <= 4  # Policy max_calls respected
    assert min(guarded.consumed_lrs) >= 0.05  # Policy min_lr respected
    assert guarded.consumed_lrs[-1] < 2.2  # Guard actively reduced LR
    assert max(guarded.kls[2:]) < max(bare.kls[2:])  # Post-intervention peak KL strictly controlled
    assert guarded.losses[-1] < bare.losses[-1]  # Guarded run stabilizes loss vs unguarded


def test_pytrio_async_joint_checkpoint_recovery_bit_exact(tmp_path: Path) -> None:
    async def _run() -> None:
        # 1. Uninterrupted 6-step run
        srv_full = _DeterministicPyTRIOServer(init_weight=1.0)
        exp_full = (
            Experiment("pytrio-full", artifact_dir=tmp_path / "full", enable_checkpoints=True)
            .model("sim-lora")
            .optimizer("adamw", learning_rate=0.6)
            .goal(primary_metric="loss", direction="min", target=0.0, max_steps=10)
            .interventions(InterventionPolicy.learning_rate(max_calls=10, cooldown_steps=0, min_lr=0.01, max_lr=1.0))
            .agent(KLDivergenceGuard(max_kl=0.10, metric="dpo/kl_penalty", reduce_factor=0.5, min_lr=0.01, cooldown_steps=0))
        )
        ad_full = build_pytrio_adapter(exp_full.bridge(), learning_rate=0.6)
        for step in range(1, 7):
            fwdbwd = srv_full.forward_backward(target=0.0)
            optim = srv_full.optim_step(ad_full.current_adam_params())
            ad_full.report_pytrio_step(fwdbwd, optim, step=step)
        full_counts = dict(ad_full.bridge.intervention_tracker.counts)
        ad_full.finish()

        # 2. Interrupted at step 3, saved via save_state_and_publish_async, resumed via restore_state_async
        srv_split = _DeterministicPyTRIOServer(init_weight=1.0)

        def _make_split_adapter() -> Any:
            exp_s = (
                Experiment("pytrio-split", artifact_dir=tmp_path / "split", enable_checkpoints=True)
                .model("sim-lora")
                .optimizer("adamw", learning_rate=0.6)
                .goal(primary_metric="loss", direction="min", target=0.0, max_steps=10)
                .interventions(InterventionPolicy.learning_rate(max_calls=10, cooldown_steps=0, min_lr=0.01, max_lr=1.0))
                .agent(KLDivergenceGuard(max_kl=0.10, metric="dpo/kl_penalty", reduce_factor=0.5, min_lr=0.01, cooldown_steps=0))
            )
            return build_pytrio_adapter(exp_s.bridge(), learning_rate=0.6)

        ad_part1 = _make_split_adapter()
        for step in range(1, 4):
            fwdbwd = srv_split.forward_backward(target=0.0)
            optim = srv_split.optim_step(ad_part1.current_adam_params())
            ad_part1.report_pytrio_step(fwdbwd, optim, step=step)
        await ad_part1.save_state_and_publish_async(srv_split, step=3, required=True)
        ad_part1.finish()

        # Mutate server state to prove restore actually loads the snapshot.
        srv_split.weight = 999.0
        srv_split.momentum = -999.0

        ad_part2 = _make_split_adapter()
        await ad_part2.restore_state_async(srv_split, step=3, restore_optimizer=True)
        for step in range(4, 7):
            fwdbwd = srv_split.forward_backward(target=0.0)
            optim = srv_split.optim_step(ad_part2.current_adam_params())
            ad_part2.report_pytrio_step(fwdbwd, optim, step=step)
        split_counts = dict(ad_part2.bridge.intervention_tracker.counts)
        ad_part2.finish()

        assert srv_split.consumed_lrs == srv_full.consumed_lrs
        assert srv_split.losses == srv_full.losses
        assert srv_split.weight == srv_full.weight
        assert split_counts == full_counts

    asyncio.run(_run())
