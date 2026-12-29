from __future__ import annotations

from fractions import Fraction

import pytest

from wetrain import Goal


@pytest.mark.parametrize(
    "config",
    [
        {"primary_metric": ""},
        {"primary_metric": "   "},
        {"direction": "maximize"},
        {"target": float("nan")},
        {"target": float("inf")},
        {"target": True},
        {"target": "0.5"},
        {"max_steps": 0},
        {"max_steps": -1},
        {"max_steps": 1.5},
        {"max_steps": True},
        {"steps_per_epoch": -1},
        {"steps_per_epoch": 1.5},
        {"steps_per_epoch": True},
    ],
)
def test_goal_rejects_invalid_configuration(config: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        Goal(**config)


def test_goal_normalizes_valid_real_targets_and_index_step_counts() -> None:
    goal = Goal(
        primary_metric=" reward ",
        target=Fraction(1, 2),
        max_steps=4,
        steps_per_epoch=2,
    )

    assert goal.primary_metric == "reward"
    assert goal.target == 0.5
    assert goal.max_steps == 4
    assert goal.steps_per_epoch == 2


@pytest.mark.parametrize("metric", [float("nan"), float("inf"), float("-inf")])
def test_goal_ignores_non_finite_metric_values(metric: float) -> None:
    goal = Goal(primary_metric="reward", direction="max", target=1.0)

    assert goal.reached(metric) is False
    assert goal.progress(metric, 0.25) is None
    assert goal.progress(0.5, metric) is None


@pytest.mark.parametrize(
    "goal,metric,best,expected",
    [
        (Goal(direction="min", target=-1e308), 1e308, 1e308, 0.0),
        (Goal(direction="min", target=-1e308), 0.0, 1e308, 0.5),
        (Goal(direction="max", target=1e308), 0.0, -1e308, 0.5),
    ],
)
def test_goal_progress_avoids_overflow_for_finite_extreme_values(
    goal: Goal,
    metric: float,
    best: float,
    expected: float,
) -> None:
    assert goal.progress(metric, best) == pytest.approx(expected)
