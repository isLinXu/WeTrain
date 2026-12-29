"""Optional online policy adaptation for existing agents."""

from __future__ import annotations

import math
from copy import deepcopy
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from ..memory.outcome import MutationOutcome

if TYPE_CHECKING:
    from ..memory.outcome import MutationOutcome
    from .base import BaseAgent


@dataclass
class AgentPolicyAdapter:
    """Adapt conservative agent knobs from confidence-weighted outcomes.

    The adapter is opt-in: constructing it attaches the adapter to an agent,
    whose standard ``BaseAgent.reflect`` hook will call ``record_outcome``.
    It intentionally adjusts only familiar safety knobs and never bypasses
    governance or rollback policies.
    """

    agent: "BaseAgent"
    learning_rate: float = 0.05
    history_window: int = 20
    min_reduce_factor: float = 0.05
    max_reduce_factor: float = 0.99
    min_patience: int = 1
    max_patience: int = 100
    min_cooldown_steps: int = 0
    max_cooldown_steps: int = 10_000
    enable_positive_reinforcement: bool = True
    outcomes: list["MutationOutcome"] = field(default_factory=list)
    updates: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not 0.0 < self.learning_rate <= 1.0:
            raise ValueError("AgentPolicyAdapter.learning_rate must be in (0, 1].")
        if self.history_window <= 0:
            raise ValueError("AgentPolicyAdapter.history_window must be positive.")
        self.agent._policy_adapter = self  # type: ignore[attr-defined]

    def checkpoint_state(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "configuration": {
                "learning_rate": self.learning_rate,
                "history_window": self.history_window,
                "min_reduce_factor": self.min_reduce_factor,
                "max_reduce_factor": self.max_reduce_factor,
                "min_patience": self.min_patience,
                "max_patience": self.max_patience,
                "min_cooldown_steps": self.min_cooldown_steps,
                "max_cooldown_steps": self.max_cooldown_steps,
                "enable_positive_reinforcement": self.enable_positive_reinforcement,
            },
            "outcomes": [outcome.to_dict() for outcome in self.outcomes],
            "updates": deepcopy(self.updates),
            "agent_knobs": self.snapshot_knobs(),
        }

    def checkpoint_config(self) -> dict[str, Any]:
        """Return adapter options that must match before resuming its history."""
        return {
            "learning_rate": self.learning_rate,
            "history_window": self.history_window,
            "min_reduce_factor": self.min_reduce_factor,
            "max_reduce_factor": self.max_reduce_factor,
            "min_patience": self.min_patience,
            "max_patience": self.max_patience,
            "min_cooldown_steps": self.min_cooldown_steps,
            "max_cooldown_steps": self.max_cooldown_steps,
            "enable_positive_reinforcement": self.enable_positive_reinforcement,
        }

    def validate_checkpoint_state(self, state: Any) -> None:
        if not isinstance(state, dict) or set(state) != {
            "schema_version", "configuration", "outcomes", "updates", "agent_knobs"
        } or type(state["schema_version"]) is not int or state["schema_version"] != 1:
            raise ValueError("AgentPolicyAdapter checkpoint state has an invalid shape or schema")
        config = state["configuration"]
        expected = {
            "learning_rate", "history_window", "min_reduce_factor", "max_reduce_factor", "min_patience",
            "max_patience", "min_cooldown_steps", "max_cooldown_steps", "enable_positive_reinforcement",
        }
        if not isinstance(config, dict) or set(config) != expected:
            raise ValueError("AgentPolicyAdapter checkpoint configuration is invalid")
        for key in ("learning_rate", "min_reduce_factor", "max_reduce_factor"):
            value = config[key]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise ValueError(f"AgentPolicyAdapter checkpoint {key} must be finite")
        if not 0 < config["learning_rate"] <= 1:
            raise ValueError("AgentPolicyAdapter checkpoint learning_rate is invalid")
        if not 0 < config["min_reduce_factor"] <= config["max_reduce_factor"] <= 1:
            raise ValueError("AgentPolicyAdapter checkpoint reduce-factor bounds are invalid")
        for key in ("history_window", "min_patience", "max_patience", "min_cooldown_steps", "max_cooldown_steps"):
            if type(config[key]) is not int or config[key] < 0:
                raise ValueError(f"AgentPolicyAdapter checkpoint {key} is invalid")
        if config["history_window"] <= 0 or config["min_patience"] > config["max_patience"]:
            raise ValueError("AgentPolicyAdapter checkpoint patience or history bounds are invalid")
        if config["min_cooldown_steps"] > config["max_cooldown_steps"]:
            raise ValueError("AgentPolicyAdapter checkpoint cooldown bounds are invalid")
        if type(config["enable_positive_reinforcement"]) is not bool:
            raise ValueError("AgentPolicyAdapter checkpoint reinforcement flag must be boolean")

        outcomes = state["outcomes"]
        if not isinstance(outcomes, list) or len(outcomes) > config["history_window"]:
            raise ValueError("AgentPolicyAdapter checkpoint outcomes are invalid")
        for payload in outcomes:
            self._validate_outcome(payload)
        updates = state["updates"]
        if not isinstance(updates, list) or len(updates) > config["history_window"]:
            raise ValueError("AgentPolicyAdapter checkpoint updates are invalid")
        for update in updates:
            if not isinstance(update, dict) or set(update) != {"reward", "changes"}:
                raise ValueError("AgentPolicyAdapter checkpoint update has an invalid shape")
            reward = update["reward"]
            changes = update["changes"]
            if isinstance(reward, bool) or not isinstance(reward, (int, float)) or not math.isfinite(float(reward)):
                raise ValueError("AgentPolicyAdapter checkpoint update reward must be finite")
            if not isinstance(changes, dict) or any(not isinstance(key, str) for key in changes):
                raise ValueError("AgentPolicyAdapter checkpoint update changes must be an object")
            for value in changes.values():
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                    raise ValueError("AgentPolicyAdapter checkpoint knob changes must be finite numbers")
        knobs = state["agent_knobs"]
        allowed_knobs = {"patience", "plateau_patience", "reduce_factor", "aggressive_factor", "cooldown_steps"}
        if not isinstance(knobs, dict) or set(knobs) - allowed_knobs:
            raise ValueError("AgentPolicyAdapter checkpoint agent_knobs are invalid")
        for key, value in knobs.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise ValueError(f"AgentPolicyAdapter checkpoint knob {key} must be finite")

    @staticmethod
    def _validate_outcome(payload: Any) -> None:
        if not isinstance(payload, dict):
            raise ValueError("AgentPolicyAdapter checkpoint outcome must be an object")
        try:
            outcome = MutationOutcome.from_dict(payload)
        except (TypeError, ValueError) as exc:
            raise ValueError("AgentPolicyAdapter checkpoint outcome is invalid") from exc
        for key in ("action", "agent_name", "category", "metric"):
            if not isinstance(getattr(outcome, key), str) or not getattr(outcome, key):
                raise ValueError(f"AgentPolicyAdapter checkpoint outcome {key} is invalid")
        for key in ("applied_step", "evaluated_step", "sample_size_before", "sample_size_after"):
            if type(getattr(outcome, key)) is not int or getattr(outcome, key) < 0:
                raise ValueError(f"AgentPolicyAdapter checkpoint outcome {key} is invalid")
        for key in (
            "metric_before", "metric_after", "trend_before", "trend_after", "causal_effect", "confidence",
            "lower_bound", "upper_bound",
        ):
            value = getattr(outcome, key)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise ValueError(f"AgentPolicyAdapter checkpoint outcome {key} must be finite")
        if not 0 <= outcome.confidence <= 1 or type(outcome.rolled_back) is not bool:
            raise ValueError("AgentPolicyAdapter checkpoint outcome confidence or rollback flag is invalid")
        if outcome.context is not None and (
            not isinstance(outcome.context, dict)
            or any(not isinstance(key, str) or not isinstance(value, (int, float)) or not math.isfinite(float(value))
                   for key, value in outcome.context.items())
        ):
            raise ValueError("AgentPolicyAdapter checkpoint outcome context is invalid")
        if outcome.similarity is not None and (
            isinstance(outcome.similarity, bool)
            or not isinstance(outcome.similarity, (int, float))
            or not math.isfinite(float(outcome.similarity))
        ):
            raise ValueError("AgentPolicyAdapter checkpoint outcome similarity is invalid")

    def load_checkpoint_state(self, state: Any) -> None:
        self.validate_checkpoint_state(state)
        for key, value in state["configuration"].items():
            setattr(self, key, value)
        self.outcomes = [MutationOutcome.from_dict(payload) for payload in state["outcomes"]]
        self.updates = deepcopy(state["updates"])
        self.load_knobs(state["agent_knobs"])

    def record_outcome(self, outcome: "MutationOutcome") -> None:
        self.outcomes.append(outcome)
        if len(self.outcomes) > self.history_window:
            del self.outcomes[: -self.history_window]
        self._adapt()

    @property
    def recent_reward(self) -> float:
        if not self.outcomes:
            return 0.0
        return sum(outcome.reward for outcome in self.outcomes) / len(self.outcomes)

    def snapshot_knobs(self) -> dict[str, Any]:
        """Export current tunable knobs on the attached agent for persistence across runs."""
        knobs: dict[str, Any] = {}
        for name in ("patience", "plateau_patience", "reduce_factor", "aggressive_factor", "cooldown_steps"):
            if hasattr(self.agent, name):
                knobs[name] = getattr(self.agent, name)
        return knobs

    def load_knobs(self, knobs: dict[str, Any]) -> None:
        """Restore tunable knobs onto the attached agent within configured bounds."""
        agent: Any = self.agent
        for name, val in knobs.items():
            if not hasattr(agent, name):
                continue
            if name in {"patience", "plateau_patience"} and isinstance(val, (int, float)):
                setattr(agent, name, max(self.min_patience, min(self.max_patience, int(val))))
            elif name in {"reduce_factor", "aggressive_factor"} and isinstance(val, (int, float)):
                setattr(agent, name, max(self.min_reduce_factor, min(self.max_reduce_factor, float(val))))
            elif name == "cooldown_steps" and isinstance(val, (int, float)):
                setattr(agent, name, max(self.min_cooldown_steps, min(self.max_cooldown_steps, int(val))))

    def to_dict(self) -> dict[str, Any]:
        return {
            "agent": getattr(self.agent, "name", self.agent.__class__.__name__),
            "learning_rate": self.learning_rate,
            "history_window": self.history_window,
            "outcome_count": len(self.outcomes),
            "recent_reward": self.recent_reward,
            "knobs": self.snapshot_knobs(),
            "updates": list(self.updates),
        }

    def _adapt(self) -> None:
        reward = self.recent_reward
        if not self.outcomes or abs(reward) <= 1e-12:
            return
        changes: dict[str, Any] = {}
        agent: Any = self.agent

        # A negative reward means past interventions degraded the trajectory.
        # Become less eager to intervene and make LR reductions less abrupt.
        if reward < 0:
            for attr in ("patience", "plateau_patience"):
                if hasattr(agent, attr):
                    current = int(getattr(agent, attr))
                    updated = min(self.max_patience, current + max(1, round(abs(reward) / self.learning_rate)))
                    if updated != current:
                        setattr(agent, attr, updated)
                        changes[attr] = updated

            for attr in ("reduce_factor", "aggressive_factor"):
                if hasattr(agent, attr):
                    current_factor = float(getattr(agent, attr))
                    updated_factor: float = min(
                        self.max_reduce_factor,
                        max(self.min_reduce_factor, current_factor + self.learning_rate * math.tanh(abs(reward))),
                    )
                    if updated_factor != current_factor:
                        setattr(agent, attr, updated_factor)
                        changes[attr] = updated_factor

            if hasattr(agent, "cooldown_steps"):
                current = int(agent.cooldown_steps)
                updated = min(self.max_cooldown_steps, current + 1)
                if updated != current:
                    agent.cooldown_steps = updated
                    changes["cooldown_steps"] = updated
        elif self.enable_positive_reinforcement and reward > 0:
            # High-confidence positive reward: gently tighten responsiveness
            # and strengthen decisive decay within safe bounds.
            latest = self.outcomes[-1]
            if latest.confidence >= 0.55 and not latest.rolled_back:
                for attr in ("patience", "plateau_patience"):
                    if hasattr(agent, attr):
                        current = int(getattr(agent, attr))
                        updated = max(self.min_patience, current - 1) if reward >= self.learning_rate else current
                        if updated != current:
                            setattr(agent, attr, updated)
                            changes[attr] = updated

                for attr in ("reduce_factor", "aggressive_factor"):
                    if hasattr(agent, attr):
                        current_factor = float(getattr(agent, attr))
                        step_delta = 0.5 * self.learning_rate * math.tanh(reward)
                        updated_factor = max(
                            self.min_reduce_factor,
                            min(self.max_reduce_factor, current_factor - step_delta),
                        )
                        if abs(updated_factor - current_factor) > 1e-12:
                            setattr(agent, attr, updated_factor)
                            changes[attr] = updated_factor

        if changes:
            self.updates.append({"reward": reward, "changes": changes})
            if len(self.updates) > self.history_window:
                del self.updates[: -self.history_window]
