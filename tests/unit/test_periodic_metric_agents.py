"""Tests for periodic validation metric freshness and StageMachineAgent policy pairing."""

from __future__ import annotations

from pathlib import Path

import pytest

from wetrain import (
    Experiment,
    InterventionPolicy,
    PlateauLRDecayAgent,
    StageMachineAgent,
    TrainingState,
)


def test_training_state_metric_is_fresh_semantics() -> None:
    st = TrainingState(step=1, metrics={"loss": 1.0, "val_loss": 2.0})
    # Manual state (updated_metrics is None): backwards-compatible fallback.
    assert st.metric_is_fresh("loss") is True
    assert st.metric_is_fresh("val_loss") is True
    assert st.metric_is_fresh("missing") is False

    # Populated updated_metrics: distinguishes freshly reported vs carried-over keys.
    st.updated_metrics = frozenset({"loss"})
    assert st.metric_is_fresh("loss") is True
    assert st.metric_is_fresh("val_loss") is False


def test_plateau_agent_ignores_stale_periodic_val_loss_between_evals(tmp_path: Path) -> None:
    exp = (
        Experiment("periodic-plateau", artifact_dir=tmp_path, enable_checkpoints=False)
        .model("toy")
        .optimizer("adamw", learning_rate=1e-3)
        .goal(primary_metric="val_loss", direction="min", target=0.0, max_steps=40)
        .interventions(InterventionPolicy.learning_rate(max_calls=10, cooldown_steps=0, min_lr=1e-5, max_lr=1e-2))
        .agent(PlateauLRDecayAgent(metric="val_loss", patience=2, factor=0.5, min_lr=1e-5, cooldown_steps=0))
    )
    bridge = exp.bridge()

    # Step 10: initial val_loss=2.0 -> best_val=2.0, no decay.
    for step in range(1, 10):
        bridge.observe_step(step=step, metrics={"loss": 2.5 - 0.01 * step})
    bridge.observe_step(step=10, metrics={"loss": 2.0, "val_loss": 2.0})
    assert bridge.state.learning_rate == pytest.approx(1e-3)

    # Steps 11..19: only training loss reported; stale val_loss must NOT trigger decay.
    for step in range(11, 20):
        bridge.observe_step(step=step, metrics={"loss": 1.9})
    assert bridge.state.learning_rate == pytest.approx(1e-3)

    # Step 20: 1st fresh non-improving val_loss -> stalled_updates=1 (< patience=2), no decay.
    bridge.observe_step(step=20, metrics={"loss": 1.9, "val_loss": 2.05})
    assert bridge.state.learning_rate == pytest.approx(1e-3)

    # Steps 21..29: still no fresh val_loss -> no decay.
    for step in range(21, 30):
        bridge.observe_step(step=step, metrics={"loss": 1.85})
    assert bridge.state.learning_rate == pytest.approx(1e-3)

    # Step 30: 2nd fresh non-improving val_loss -> stalled_updates=2 == patience -> decays to 5e-4.
    bridge.observe_step(step=30, metrics={"loss": 1.85, "val_loss": 2.02})
    assert bridge.state.learning_rate == pytest.approx(5e-4)
    assert bridge.intervention_tracker.counts.get("adjust_learning_rate", 0) == 1
    bridge.finish()


def test_stage_machine_periodic_val_loss_and_stage_machine_policy_warmup(tmp_path: Path) -> None:
    agent = StageMachineAgent(
        metric="val_loss",
        warmup_steps=5,
        target_lr=1e-3,
        min_lr=1e-5,
        plateau_patience=2,
        enable_mild_reduce=False,
        aggressive_factor=0.5,
        cooldown_steps=2,
    )
    exp = (
        Experiment("periodic-fsm", artifact_dir=tmp_path, enable_checkpoints=False)
        .model("toy")
        .optimizer("adamw", learning_rate=1e-3)
        .goal(primary_metric="val_loss", direction="min", target=0.0, max_steps=40)
        .interventions(InterventionPolicy.stage_machine(max_calls=20, min_lr=1e-5, max_lr=1e-2))
        .agent(agent)
    )
    bridge = exp.bridge()

    # Warmup steps 1..5: InterventionPolicy.stage_machine allows full ramp to target_lr=1e-3.
    warmup_lrs: list[float] = []
    for step in range(1, 6):
        bridge.observe_step(step=step, metrics={"loss": 3.0 - 0.1 * step})
        assert bridge.state.learning_rate is not None
        warmup_lrs.append(float(bridge.state.learning_rate))
    assert warmup_lrs[-1] == pytest.approx(1e-3)
    assert warmup_lrs == sorted(warmup_lrs)

    # Step 10: first val_loss=2.0 -> sets best, enters PLATEAU_WATCH with 0 stalls.
    for step in range(6, 10):
        bridge.observe_step(step=step, metrics={"loss": 2.1})
    bridge.observe_step(step=10, metrics={"loss": 2.0, "val_loss": 2.0})
    assert bridge.state.learning_rate == pytest.approx(1e-3)

    # Steps 11..19: no fresh val_loss -> stall count must remain 0, LR stays 1e-3.
    for step in range(11, 20):
        bridge.observe_step(step=step, metrics={"loss": 1.95})
    assert bridge.state.learning_rate == pytest.approx(1e-3)

    # Step 20 (stall 1) -> still 1e-3; Step 30 (stall 2 == patience) -> decays to 5e-4.
    bridge.observe_step(step=20, metrics={"loss": 1.95, "val_loss": 2.05})
    assert bridge.state.learning_rate == pytest.approx(1e-3)
    for step in range(21, 30):
        bridge.observe_step(step=step, metrics={"loss": 1.92})
    assert bridge.state.learning_rate == pytest.approx(1e-3)
    bridge.observe_step(step=30, metrics={"loss": 1.92, "val_loss": 2.04})
    assert bridge.state.learning_rate == pytest.approx(5e-4)
    bridge.finish()


def test_plateau_agent_loads_legacy_v1_checkpoint_without_stalled_updates() -> None:
    agent = PlateauLRDecayAgent(patience=2)
    saved = agent.checkpoint_state()
    legacy = {k: v for k, v in saved.items() if k != "stalled_updates"}
    restored = PlateauLRDecayAgent(patience=2)
    restored.load_checkpoint_state(legacy)
    assert restored._stalled_updates == 0
