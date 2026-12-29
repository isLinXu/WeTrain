from __future__ import annotations

import pytest

from wetrain import (
    AgentDecision,
    InterventionPolicy,
    InterventionRule,
    InterventionTracker,
    NumericLimit,
    TrainingState,
)


@pytest.mark.parametrize(
    ("field_name", "value"),
    [
        ("min_value", float("nan")),
        ("max_value", float("inf")),
        ("max_relative_change", -0.1),
        ("min_value", True),
        ("max_value", 10**500),
    ],
)
def test_numeric_limits_reject_non_finite_or_invalid_bounds(field_name, value):
    with pytest.raises(ValueError, match="NumericLimit"):
        NumericLimit(**{field_name: value})


def test_numeric_limits_reject_empty_intersections():
    with pytest.raises(ValueError, match="must not exceed"):
        NumericLimit(min_value=0.5, max_value=0.4)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"max_calls": -1}, "max_calls"),
        ({"max_calls": True}, "max_calls"),
        ({"cooldown_steps": -1}, "cooldown_steps"),
        ({"cooldown_steps": True}, "cooldown_steps"),
    ],
)
def test_intervention_rules_reject_invalid_budgets(kwargs, message):
    with pytest.raises(ValueError, match=message):
        InterventionRule(**kwargs)


def test_merging_policies_intersects_guardrails_and_copies_rules():
    base = InterventionPolicy.learning_rate(
        max_calls=5,
        cooldown_steps=2,
        min_lr=0.01,
        max_lr=0.5,
        max_relative_change=0.5,
    )
    stricter = InterventionPolicy.learning_rate(
        max_calls=2,
        cooldown_steps=4,
        min_lr=0.05,
        max_lr=0.3,
        max_relative_change=0.2,
    )

    merged = base.merge(stricter)
    rule = merged.rules["adjust_learning_rate"]
    limit = rule.numeric_limits["learning_rate"]
    assert rule.max_calls == 2
    assert rule.cooldown_steps == 4
    assert limit.min_value == 0.05
    assert limit.max_value == 0.3
    assert limit.max_relative_change == 0.2

    limit.max_value = 0.1
    assert base.rules["adjust_learning_rate"].numeric_limits["learning_rate"].max_value == 0.5
    assert stricter.rules["adjust_learning_rate"].numeric_limits["learning_rate"].max_value == 0.3


def test_merging_policies_rejects_disjoint_numeric_ranges():
    lower = InterventionPolicy.learning_rate(min_lr=0.0, max_lr=0.4)
    upper = InterventionPolicy.learning_rate(min_lr=0.6, max_lr=1.0)

    with pytest.raises(ValueError, match="must not exceed"):
        lower.merge(upper)


def test_merged_policy_enforces_the_intersection_during_review():
    left = InterventionPolicy.learning_rate(max_calls=4, min_lr=0.01, max_lr=0.5)
    right = InterventionPolicy.learning_rate(max_calls=2, min_lr=0.05, max_lr=0.3)
    merged = left.merge(right)
    state = TrainingState(step=3, learning_rate=0.1)

    outside_range = merged.review(
        AgentDecision("adjust_learning_rate", "below merged floor", {"learning_rate": 0.02}),
        state,
        InterventionTracker(),
    )
    exhausted_budget = merged.review(
        AgentDecision("adjust_learning_rate", "budget exhausted", {"learning_rate": 0.1}),
        state,
        InterventionTracker(counts={"adjust_learning_rate": 2}),
    )

    assert not outside_range.allowed
    assert not exhausted_budget.allowed


def test_mutated_invalid_policy_fails_closed_during_review():
    policy = InterventionPolicy.learning_rate(max_calls=1)
    policy.rules["adjust_learning_rate"].numeric_limits["learning_rate"].max_value = float("nan")
    decision = AgentDecision("adjust_learning_rate", "invalid policy test", {"learning_rate": 0.05})

    with pytest.raises(ValueError, match="NumericLimit.max_value"):
        policy.review(decision, TrainingState(step=1), InterventionTracker())


def test_policy_rejects_whitespace_action_names():
    with pytest.raises(ValueError, match="surrounding whitespace"):
        InterventionPolicy({" adjust_learning_rate": InterventionRule(max_calls=1)})


def test_policy_review_rejects_unrepresentable_agent_values():
    policy = InterventionPolicy.learning_rate(max_calls=1)
    decision = AgentDecision("adjust_learning_rate", "large integer", {"learning_rate": 10**500})

    review = policy.review(decision, TrainingState(step=1), InterventionTracker())

    assert not review.allowed
    assert "not numeric" in review.reason


def test_training_mutation_requires_an_explicit_rule_but_control_actions_do_not():
    policy = InterventionPolicy()
    missing_lr_rule = policy.review(
        AgentDecision("adjust_learning_rate", "unconfigured", {"learning_rate": 0.05}),
        TrainingState(step=1),
        InterventionTracker(),
    )
    unruled_control_action = policy.review(
        AgentDecision("stop_training", "stop", {}),
        TrainingState(step=1),
        InterventionTracker(),
    )

    assert not missing_lr_rule.allowed
    assert "explicit InterventionRule" in missing_lr_rule.reason
    assert unruled_control_action.allowed


def test_optimizer_switch_rule_also_requires_lr_rule():
    policy = InterventionPolicy(rules={"switch_optimizer": InterventionRule(max_calls=1)})

    review = policy.review(
        AgentDecision("switch_optimizer", "replace optimizer", {"optimizer_name": "adam"}),
        TrainingState(step=1),
        InterventionTracker(),
    )

    assert not review.allowed
    assert "adjust_learning_rate" in review.reason


def test_restore_checkpoint_helper_authorizes_restore_with_a_default_budget():
    policy = InterventionPolicy.restore_checkpoint()

    assert policy.rules["restore_checkpoint"].max_calls == 3
    review = policy.review(
        AgentDecision("restore_checkpoint", "recover", {}),
        TrainingState(step=1),
        InterventionTracker(),
    )
    exhausted = policy.review(
        AgentDecision("restore_checkpoint", "recover again", {}),
        TrainingState(step=5),
        InterventionTracker(counts={"restore_checkpoint": 3}),
    )

    assert review.allowed
    assert not exhausted.allowed
    assert "budget exhausted" in exhausted.reason


def test_with_restore_checkpoint_merges_without_loosening_the_lr_rule():
    policy = InterventionPolicy.learning_rate(max_calls=2, min_lr=0.01).with_restore_checkpoint(max_calls=1)

    assert set(policy.rules) == {"adjust_learning_rate", "restore_checkpoint"}
    assert policy.rules["adjust_learning_rate"].max_calls == 2
    assert policy.rules["adjust_learning_rate"].numeric_limits["learning_rate"].min_value == 0.01
    assert policy.rules["restore_checkpoint"].max_calls == 1
