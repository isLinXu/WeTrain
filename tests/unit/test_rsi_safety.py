from __future__ import annotations

from pathlib import Path

from wetrain import Experiment, MutationOutcome, RSISafetyGuard


def outcome(*, category: str = "improved", before: float = 1.0, after: float = 0.9, action: str = "adjust_learning_rate") -> MutationOutcome:
    return MutationOutcome(
        action=action,
        agent_name="agent",
        applied_step=1,
        evaluated_step=2,
        metric_before=before,
        metric_after=after,
        trend_before=0.0,
        trend_after=-0.1,
        causal_effect=0.1 if category == "improved" else 0.0,
        confidence=1.0,
        category=category,
    )


def test_safety_guard_latches_on_repeated_improvements() -> None:
    guard = RSISafetyGuard(max_consecutive_improvements=2, max_improvement_rate=10.0)
    assert guard.check([outcome(), outcome()]).allowed
    decision = guard.check([outcome(), outcome(), outcome()])
    assert decision.allowed is False
    assert guard.blocked is True
    assert guard.check([]).reason == decision.reason
    guard.reset()
    assert guard.check([]).allowed


def test_safety_guard_blocks_large_single_step_change() -> None:
    guard = RSISafetyGuard(max_improvement_rate=0.1)
    decision = guard.check([outcome(before=1.0, after=0.7)])
    assert decision.allowed is False
    assert "improvement rate" in decision.reason


def test_experiment_exposes_rsi_safety_configuration(tmp_path: Path) -> None:
    experiment = Experiment("safety-config").artifacts(tmp_path).rsi_safety(
        max_consecutive_improvements=3,
        max_improvement_rate=0.2,
    )
    assert experiment.rsi_safety_guard is not None
    config = experiment.graph.get("rsi_safety").config
    assert config["enabled"] is True
    assert config["max_consecutive_improvements"] == 3
