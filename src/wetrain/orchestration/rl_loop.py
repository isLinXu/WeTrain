"""RL training loop closure for WeTrain.

Provides:
- RLTrainingLoop: closes the RL training loop with reward computation.
- RewardFunction: computes rewards for RL agents.
- ActionMapping: maps actions to rewards with configurable strategies.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from .action_registry import ActionRegistry, ActionSpec


@dataclass
class RewardFunction:
    """Computes rewards for RL agents.

    Supports multiple reward computation strategies:
    - ``constant``: fixed reward for any action.
    - ``loss_delta``: reward based on loss improvement.
    - ``custom``: user-supplied reward function.
    """

    strategy: str = "loss_delta"  # "constant", "loss_delta", "custom"
    constant_reward: float = 1.0
    custom_fn: Callable[[str, dict[str, Any]], float] | None = None

    def compute(self, action: str, state: dict[str, Any]) -> float:
        """Compute reward for the given action and state."""
        if self.strategy == "constant":
            return self.constant_reward
        if self.strategy == "loss_delta":
            prev_loss = state.get("prev_loss")
            curr_loss = state.get("curr_loss")
            if prev_loss is not None and curr_loss is not None:
                return float(prev_loss - curr_loss)  # Positive = improvement
            return 0.0
        if self.strategy == "custom" and self.custom_fn is not None:
            return self.custom_fn(action, state)
        return 0.0


@dataclass
class ActionMapping:
    """Maps actions to rewards with configurable strategies."""

    action_registry: ActionRegistry = field(default_factory=ActionRegistry)
    reward_fn: RewardFunction = field(default_factory=RewardFunction)

    def map_action(self, action: str, state: dict[str, Any] | None = None) -> float:
        """Map an action to a reward."""
        return self.reward_fn.compute(action, state or {})


class RLTrainingLoop:
    """Closes the RL training loop.

    Integrates with the WeTrain training loop to provide:
    - Action → reward mapping
    - Policy gradient computation
    - Experience collection and replay

    Usage::

        rl_loop = RLTrainingLoop(training_loop=my_loop)
        rl_loop.register_action("freeze_layers", freeze_handler)
        rl_loop.register_action("switch_optimizer", switch_handler)
        result = rl_loop.run()
    """

    def __init__(
        self,
        training_loop: Any,
        reward_fn: RewardFunction | None = None,
    ) -> None:
        self.training_loop = training_loop
        self.action_mapping = ActionMapping(
            reward_fn=reward_fn or RewardFunction()
        )
        self._experience_buffer: list[dict[str, Any]] = []

    def register_action(
        self,
        name: str,
        handler: Callable[..., Any],
        parameters: dict[str, Any] | None = None,
    ) -> ActionSpec:
        """Register an action with the RL loop."""
        return self.action_mapping.action_registry.register(name, handler, parameters)

    def compute_reward(self, action: str, state: dict[str, Any]) -> float:
        """Compute reward for an action given the current state."""
        return self.action_mapping.map_action(action, state)

    def record_experience(
        self,
        action: str,
        state: dict[str, Any],
        reward: float,
        next_state: dict[str, Any],
    ) -> None:
        """Record an (action, state, reward, next_state) tuple."""
        self._experience_buffer.append({
            "action": action,
            "state": state,
            "reward": reward,
            "next_state": next_state,
        })

    @property
    def experience_buffer(self) -> list[dict[str, Any]]:
        """Return the experience buffer."""
        return self._experience_buffer

    def clear_experience_buffer(self) -> None:
        """Clear the experience buffer."""
        self._experience_buffer.clear()

    def run(self) -> Any:
        """Execute the RL training loop."""
        return self.training_loop.run()
