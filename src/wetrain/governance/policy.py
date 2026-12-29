from __future__ import annotations

from dataclasses import asdict, dataclass, field
from math import isfinite
from typing import TYPE_CHECKING, Any

from .action_contract import (
    INTERVENTION_ACTION_DEPENDENCIES as INTERVENTION_ACTION_DEPENDENCIES,
)
from .action_contract import (
    INTERVENTION_REQUIRED_ACTIONS as INTERVENTION_REQUIRED_ACTIONS,
)
from .action_contract import (
    canonical_action as canonical_action,
)

if TYPE_CHECKING:
    from ..agents import AgentDecision
    from ..core.state import TrainingState


@dataclass(slots=True)
class NumericLimit:
    min_value: float | None = None
    max_value: float | None = None
    max_relative_change: float | None = None

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Reject invalid bounds, including values that disable comparisons."""
        minimum = _finite_limit(self.min_value, "min_value")
        maximum = _finite_limit(self.max_value, "max_value")
        relative = _finite_limit(self.max_relative_change, "max_relative_change")
        if minimum is not None and maximum is not None and minimum > maximum:
            raise ValueError("NumericLimit.min_value must not exceed max_value")
        if relative is not None and relative < 0:
            raise ValueError("NumericLimit.max_relative_change must be non-negative")


@dataclass(slots=True)
class InterventionRule:
    max_calls: int | None = None
    cooldown_steps: int = 0
    numeric_limits: dict[str, NumericLimit] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Validate mutable rule contents before they govern a mutation."""
        if self.max_calls is not None and (type(self.max_calls) is not int or self.max_calls < 0):
            raise ValueError("InterventionRule.max_calls must be a non-negative integer or None")
        if type(self.cooldown_steps) is not int or self.cooldown_steps < 0:
            raise ValueError("InterventionRule.cooldown_steps must be a non-negative integer")
        if not isinstance(self.numeric_limits, dict):
            raise TypeError("InterventionRule.numeric_limits must be a mapping")
        for field_name, limit in self.numeric_limits.items():
            if not isinstance(field_name, str) or not field_name.strip():
                raise ValueError("numeric limit field names must be non-empty strings")
            if not isinstance(limit, NumericLimit):
                raise TypeError(f"numeric limit for {field_name!r} must be a NumericLimit")
            limit.validate()

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_calls": self.max_calls,
            "cooldown_steps": self.cooldown_steps,
            "numeric_limits": {
                field_name: asdict(limit)
                for field_name, limit in self.numeric_limits.items()
            },
        }


@dataclass(slots=True)
class InterventionReview:
    allowed: bool
    reason: str


@dataclass(slots=True)
class InterventionTracker:
    counts: dict[str, int] = field(default_factory=dict)
    last_steps: dict[str, int] = field(default_factory=dict)

    def record(self, action: str, step: int) -> None:
        action = canonical_action(action)
        self.counts[action] = self.counts.get(action, 0) + 1
        self.last_steps[action] = step

    def to_dict(self) -> dict[str, Any]:
        return {
            "counts": dict(self.counts),
            "last_steps": dict(self.last_steps),
        }


@dataclass(slots=True)
class InterventionPolicy:
    rules: dict[str, InterventionRule] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.rules, dict):
            raise TypeError("InterventionPolicy.rules must be a mapping")
        normalized: dict[str, InterventionRule] = {}
        for action, rule in self.rules.items():
            if not isinstance(action, str) or not action.strip():
                raise ValueError("intervention action names must be non-empty strings")
            if action != action.strip():
                raise ValueError("intervention action names must not contain surrounding whitespace")
            if not isinstance(rule, InterventionRule):
                raise TypeError(f"intervention rule for {action!r} must be an InterventionRule")
            key = canonical_action(action)
            if key in normalized:
                raise ValueError(f"Duplicate intervention rules for {key}")
            rule.validate()
            normalized[key] = rule
        self.rules = normalized

    @classmethod
    def learning_rate(
        cls,
        *,
        max_calls: int | None = None,
        cooldown_steps: int = 0,
        min_lr: float | None = None,
        max_lr: float | None = None,
        max_relative_change: float | None = None,
    ) -> "InterventionPolicy":
        return cls(
            rules={
                "adjust_learning_rate": InterventionRule(
                    max_calls=max_calls,
                    cooldown_steps=cooldown_steps,
                    numeric_limits={
                        "learning_rate": NumericLimit(
                            min_value=min_lr,
                            max_value=max_lr,
                            max_relative_change=max_relative_change,
                        )
                    },
                )
            }
        )

    @classmethod
    def restore_checkpoint(
        cls,
        *,
        max_calls: int | None = 3,
        cooldown_steps: int = 0,
    ) -> "InterventionPolicy":
        """Convenience policy explicitly authorizing checkpoint restore."""
        return cls(
            rules={
                "restore_checkpoint": InterventionRule(
                    max_calls=max_calls,
                    cooldown_steps=cooldown_steps,
                )
            }
        )

    def with_restore_checkpoint(
        self,
        *,
        max_calls: int | None = 3,
        cooldown_steps: int = 0,
    ) -> "InterventionPolicy":
        """Return a merged policy that also authorizes checkpoint restore."""
        return self.merge(type(self).restore_checkpoint(max_calls=max_calls, cooldown_steps=cooldown_steps))

    @classmethod
    def stage_machine(
        cls,
        *,
        max_calls: int | None = None,
        min_lr: float | None = None,
        max_lr: float | None = None,
        max_relative_change: float | None = None,
    ) -> "InterventionPolicy":
        """Convenience LR policy paired with :class:`StageMachineAgent`.

        Sets outer ``cooldown_steps=0`` so per-step warmup ramps are not
        starved by outer cooldown, while :class:`StageMachineAgent` enforces
        its own per-phase cooldown after warmup and this policy still governs
        ``max_calls``, ``min_lr``, ``max_lr``, and ``max_relative_change``.
        """
        return cls.learning_rate(
            max_calls=max_calls,
            cooldown_steps=0,
            min_lr=min_lr,
            max_lr=max_lr,
            max_relative_change=max_relative_change,
        )

    @classmethod
    def rl_stability(
        cls,
        *,
        max_calls: int | None = 12,
        cooldown_steps: int = 2,
        min_lr: float | None = 1e-7,
        max_lr: float | None = 1e-2,
        min_entropy_coeff: float | None = 0.0,
        max_entropy_coeff: float | None = 1.0,
        min_kl_coeff: float | None = 0.0,
        max_kl_coeff: float | None = 10.0,
    ) -> "InterventionPolicy":
        """Convenience policy covering LR, entropy coefficient, and KL coefficient mutations."""
        return cls(
            rules={
                "adjust_learning_rate": InterventionRule(
                    max_calls=max_calls,
                    cooldown_steps=cooldown_steps,
                    numeric_limits={"learning_rate": NumericLimit(min_value=min_lr, max_value=max_lr)},
                ),
                "adjust_entropy_coefficient": InterventionRule(
                    max_calls=max_calls,
                    cooldown_steps=cooldown_steps,
                    numeric_limits={
                        "entropy_coefficient": NumericLimit(
                            min_value=min_entropy_coeff,
                            max_value=max_entropy_coeff,
                        )
                    },
                ),
                "adjust_kl_coefficient": InterventionRule(
                    max_calls=max_calls,
                    cooldown_steps=cooldown_steps,
                    numeric_limits={
                        "kl_coefficient": NumericLimit(
                            min_value=min_kl_coeff,
                            max_value=max_kl_coeff,
                        )
                    },
                ),
            }
        )

    def merge(self, other: "InterventionPolicy") -> "InterventionPolicy":
        """Combine policies using stricter intersections for shared actions.

        A merged policy cannot increase an action budget, shorten a cooldown,
        or widen a numeric range from either input. Rules are copied so later
        mutation of the result does not alter either source policy.
        """
        if not isinstance(other, InterventionPolicy):
            raise TypeError("other must be an InterventionPolicy")
        self.validate()
        other.validate()
        merged = {action: _copy_rule(rule) for action, rule in self.rules.items()}
        for action, incoming in other.rules.items():
            current = merged.get(action)
            if current is None:
                merged[action] = _copy_rule(incoming)
                continue

            field_names = sorted(current.numeric_limits.keys() | incoming.numeric_limits.keys())
            merged_limits: dict[str, NumericLimit] = {}
            for field_name in field_names:
                left = current.numeric_limits.get(field_name)
                right = incoming.numeric_limits.get(field_name)
                merged_limits[field_name] = NumericLimit(
                    min_value=_stricter_lower(
                        left.min_value if left is not None else None,
                        right.min_value if right is not None else None,
                    ),
                    max_value=_stricter_upper(
                        left.max_value if left is not None else None,
                        right.max_value if right is not None else None,
                    ),
                    max_relative_change=_stricter_upper(
                        left.max_relative_change if left is not None else None,
                        right.max_relative_change if right is not None else None,
                    ),
                )
            merged[action] = InterventionRule(
                max_calls=_stricter_budget(current.max_calls, incoming.max_calls),
                cooldown_steps=max(current.cooldown_steps, incoming.cooldown_steps),
                numeric_limits=merged_limits,
            )
        return InterventionPolicy(rules=merged)

    def validate(self) -> None:
        """Revalidate rules because policy and rule objects remain mutable."""
        if not isinstance(self.rules, dict):
            raise TypeError("InterventionPolicy.rules must be a mapping")
        for action, rule in self.rules.items():
            if (
                not isinstance(action, str)
                or not action.strip()
                or action != action.strip()
                or canonical_action(action) != action
            ):
                raise ValueError("InterventionPolicy.rules must use non-empty canonical action names")
            if not isinstance(rule, InterventionRule):
                raise TypeError(f"intervention rule for {action!r} must be an InterventionRule")
            rule.validate()

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | "InterventionPolicy") -> "InterventionPolicy":
        """Build a policy from its JSON representation without ignoring fields."""
        if isinstance(payload, InterventionPolicy):
            payload.validate()
            return payload
        if not isinstance(payload, dict) or set(payload) != {"rules"}:
            raise ValueError("InterventionPolicy payload must contain exactly a 'rules' object")
        raw_rules = payload["rules"]
        if not isinstance(raw_rules, dict):
            raise TypeError("InterventionPolicy.rules payload must be an object")

        rules: dict[str, InterventionRule] = {}
        for action, raw_rule in raw_rules.items():
            if not isinstance(raw_rule, dict):
                raise TypeError(f"InterventionPolicy rule for {action!r} must be an object")
            extra = set(raw_rule) - {"max_calls", "cooldown_steps", "numeric_limits"}
            if extra:
                raise ValueError(f"InterventionPolicy rule for {action!r} has unsupported fields: {sorted(extra)}")
            raw_limits = raw_rule.get("numeric_limits", {})
            if not isinstance(raw_limits, dict):
                raise TypeError(f"InterventionPolicy numeric_limits for {action!r} must be an object")
            limits: dict[str, NumericLimit] = {}
            for field_name, raw_limit in raw_limits.items():
                if not isinstance(raw_limit, dict):
                    raise TypeError(f"InterventionPolicy numeric limit for {field_name!r} must be an object")
                extra_limit_fields = set(raw_limit) - {"min_value", "max_value", "max_relative_change"}
                if extra_limit_fields:
                    raise ValueError(
                        f"InterventionPolicy numeric limit for {field_name!r} has unsupported fields: "
                        f"{sorted(extra_limit_fields)}"
                    )
                limits[field_name] = NumericLimit(**raw_limit)
            rules[action] = InterventionRule(
                max_calls=raw_rule.get("max_calls"),
                cooldown_steps=raw_rule.get("cooldown_steps", 0),
                numeric_limits=limits,
            )
        return cls(rules=rules)

    def review(
        self,
        decision: AgentDecision,
        state: TrainingState,
        tracker: InterventionTracker,
    ) -> InterventionReview:
        from ..agents.base import AgentDecision as _AgentDecision

        self.validate()
        decision.validate()
        decision = _AgentDecision(canonical_action(decision.action), decision.reason, decision.payload)
        requirement = intervention_rule_requirement(decision.action, self)
        if requirement is not None:
            return InterventionReview(allowed=False, reason=requirement)
        rule = self.rules.get(decision.action)
        if rule is None:
            return InterventionReview(allowed=True, reason="no intervention rule configured")

        count = tracker.counts.get(decision.action, 0)
        if rule.max_calls is not None and count >= rule.max_calls:
            return InterventionReview(
                allowed=False,
                reason=f"action budget exhausted for {decision.action}: {count}/{rule.max_calls}",
            )

        last_step = tracker.last_steps.get(decision.action)
        if last_step is not None and rule.cooldown_steps > 0:
            elapsed = state.step - last_step
            if elapsed < rule.cooldown_steps:
                return InterventionReview(
                    allowed=False,
                    reason=(
                        f"action cooldown active for {decision.action}: "
                        f"{elapsed}/{rule.cooldown_steps} steps elapsed"
                    ),
                )

        for field_name, limit in rule.numeric_limits.items():
            if field_name not in decision.payload:
                continue
            value = decision.payload[field_name]
            try:
                normalized_value = _finite_limit(value, field_name)
            except ValueError:
                return InterventionReview(
                    allowed=False,
                    reason=f"numeric intervention field {field_name} is not numeric",
                )
            if normalized_value is None:
                return InterventionReview(
                    allowed=False,
                    reason=f"numeric intervention field {field_name} is not numeric",
                )
            numeric_value = normalized_value
            if limit.min_value is not None and numeric_value < limit.min_value:
                return InterventionReview(
                    allowed=False,
                    reason=f"{field_name}={numeric_value} is below minimum {limit.min_value}",
                )
            if limit.max_value is not None and numeric_value > limit.max_value:
                return InterventionReview(
                    allowed=False,
                    reason=f"{field_name}={numeric_value} is above maximum {limit.max_value}",
                )
            baseline = self._baseline_for(decision.action, field_name, state)
            if limit.max_relative_change is not None and baseline is not None and baseline != 0:
                max_delta = abs(float(baseline)) * limit.max_relative_change
                if abs(numeric_value - float(baseline)) > max_delta:
                    return InterventionReview(
                        allowed=False,
                        reason=(
                            f"{field_name} change exceeds max relative change "
                            f"{limit.max_relative_change}"
                        ),
                    )

        return InterventionReview(allowed=True, reason="intervention rule passed")

    def to_dict(self) -> dict[str, Any]:
        return {
            "rules": {
                action: rule.to_dict()
                for action, rule in self.rules.items()
            }
        }

    def _baseline_for(self, action: str, field_name: str, state: TrainingState) -> float | None:
        if action == "adjust_learning_rate" and field_name == "learning_rate":
            return state.learning_rate
        if field_name in state.optimization and isinstance(state.optimization[field_name], (int, float)):
            return float(state.optimization[field_name])
        if field_name in state.data and isinstance(state.data[field_name], (int, float)):
            return float(state.data[field_name])
        return None


def intervention_rule_requirement(action: str, policy: InterventionPolicy | None) -> str | None:
    """Return why a built-in training mutation lacks its required explicit rule."""
    action = canonical_action(action)
    if action not in INTERVENTION_REQUIRED_ACTIONS:
        return None
    if policy is None:
        return f"{action} requires an InterventionPolicy with an explicit InterventionRule"
    required_actions = (action, *INTERVENTION_ACTION_DEPENDENCIES.get(action, ()))
    missing_actions = [required for required in required_actions if required not in policy.rules]
    if missing_actions:
        if len(missing_actions) == 1 and missing_actions[0] == action:
            return f"{action} requires an explicit InterventionRule"
        return (
            f"{action} requires explicit InterventionRule entries for "
            f"{', '.join(missing_actions)}"
        )
    return None


def _finite_limit(value: float | None, field_name: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"NumericLimit.{field_name} must be a finite number or None")
    try:
        normalized = float(value)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"NumericLimit.{field_name} must be a finite number or None") from exc
    if not isfinite(normalized):
        raise ValueError(f"NumericLimit.{field_name} must be a finite number or None")
    return normalized


def _copy_rule(rule: InterventionRule) -> InterventionRule:
    return InterventionRule(
        max_calls=rule.max_calls,
        cooldown_steps=rule.cooldown_steps,
        numeric_limits={
            name: NumericLimit(limit.min_value, limit.max_value, limit.max_relative_change)
            for name, limit in rule.numeric_limits.items()
        },
    )


def _stricter_lower(left: float | None, right: float | None) -> float | None:
    if left is None:
        return right
    if right is None:
        return left
    return max(left, right)


def _stricter_upper(left: float | None, right: float | None) -> float | None:
    if left is None:
        return right
    if right is None:
        return left
    return min(left, right)


def _stricter_budget(left: int | None, right: int | None) -> int | None:
    if left is None:
        return right
    if right is None:
        return left
    return min(left, right)
