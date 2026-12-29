"""RL-specific training supervision agents for WeTrain.

These agents target common RL training failure modes:

- :class:`KLDivergenceGuard` — reduce learning rate when KL divergence exceeds a threshold
- :class:`RewardCollapseRollbackAgent` — rollback checkpoint when reward drops sharply
- :class:`EntropyCollapseAgent` — warn and adjust when policy entropy collapses
"""

from __future__ import annotations

from math import isfinite
from typing import Any

from ..agents import AgentDecision, StatefulAgent
from ..core.goal import Goal
from ..core.graph import Graph
from ..core.protocols import MutationProvider
from ..core.state import TrainingState


class KLDivergenceGuard(StatefulAgent):
    """Reduce learning rate when KL divergence exceeds a safe threshold.

    In RL training (especially PPO/GRPO), KL divergence measures how far the
    current policy has drifted from the reference policy. When KL grows too
    large, the policy has changed too aggressively and training can become
    unstable. This agent reduces the learning rate to slow the drift.

    The agent reads ``kl_divergence`` from the metrics layer (or a custom
    metric name) and emits ``adjust_learning_rate`` decisions.
    """

    name = "kl-divergence-guard"

    def __init__(
        self,
        *,
        max_kl: float,
        metric: str = "kl_divergence",
        reduce_factor: float = 0.5,
        min_lr: float = 1e-7,
        cooldown_steps: int = 1,
    ) -> None:
        if max_kl <= 0:
            raise ValueError("KLDivergenceGuard.max_kl must be greater than 0.")
        if not 0 < reduce_factor < 1:
            raise ValueError("KLDivergenceGuard.reduce_factor must be between 0 and 1.")
        super().__init__(cooldown_steps=cooldown_steps)
        self.max_kl = max_kl
        self.metric = metric
        self.reduce_factor = reduce_factor
        self.min_lr = min_lr
        self._set_checkpoint_config({
            "max_kl": max_kl,
            "metric": metric,
            "reduce_factor": reduce_factor,
            "min_lr": min_lr,
            "cooldown_steps": self.cooldown_steps,
        })

    def observe(self, state: TrainingState) -> None:
        """Read the current KL divergence from state metrics."""
        self._kl = state.metric(self.metric)

    def decide(self, graph: Graph, state: TrainingState) -> AgentDecision | None:
        if not self._ready_to_act(state):
            return None
        kl = self._kl
        if kl is None or not isinstance(kl, (int, float)) or isinstance(kl, bool):
            self._mark_no_action(state)
            return None
        kl = float(kl)
        if not isfinite(kl) or kl <= self.max_kl:
            self._mark_no_action(state)
            return None
        current_lr = state.learning_rate
        if current_lr is None or current_lr <= self.min_lr:
            self._mark_no_action(state)
            return None
        next_lr = max(self.min_lr, float(current_lr) * self.reduce_factor)
        self._mark_deciding(state)
        return AgentDecision(
            action="adjust_learning_rate",
            reason=f"KL divergence {kl:.4f} exceeded safe threshold {self.max_kl:.4f}",
            payload={"learning_rate": next_lr, "kl_divergence": kl},
        )

    def apply(self, graph: Graph, mutations: MutationProvider, decision: AgentDecision) -> None:
        mutations.set_learning_rate(float(decision.payload["learning_rate"]))
        self._mark_action_applied(mutations, "adjust_learning_rate")
        mutations.set_diagnostic("kl_divergence_guard_action", dict(decision.payload))

    def plan(self, goal: Goal) -> dict[str, Any]:
        return {
            **self._stateful_plan(),
            "agent": self.name,
            "goal_metric": goal.primary_metric,
            "strategy": "reduce learning rate when KL divergence exceeds threshold",
            "actions": ["adjust_learning_rate"],
            "max_kl": self.max_kl,
            "metric": self.metric,
            "reduce_factor": self.reduce_factor,
            "min_lr": self.min_lr,
        }


class RewardCollapseRollbackAgent(StatefulAgent):
    """Rollback to the latest checkpoint when reward drops sharply.

    In RL training, a sudden reward collapse often indicates a catastrophic
    policy update (e.g. a bad gradient step that destroyed the policy). This
    agent detects a sharp drop in the reward metric and triggers a checkpoint
    rollback, similar to :class:`LossSpikeRollbackAgent` but targeting the
    reward signal specifically.

    The agent reads ``reward`` from the metrics layer (or a custom metric name).
    """

    name = "reward-collapse-rollback-agent"

    def __init__(
        self,
        *,
        metric: str = "reward",
        max_drop: float = 0.5,
        relative: bool = True,
        min_steps: int = 2,
        cooldown_steps: int = 3,
    ) -> None:
        if max_drop <= 0:
            raise ValueError("RewardCollapseRollbackAgent.max_drop must be greater than 0.")
        super().__init__(cooldown_steps=cooldown_steps)
        self.metric = metric
        self.max_drop = max_drop
        self.relative = relative
        self.min_steps = max(0, min_steps)
        self._set_checkpoint_config({
            "metric": metric,
            "max_drop": max_drop,
            "relative": relative,
            "min_steps": self.min_steps,
            "cooldown_steps": self.cooldown_steps,
        })

    def decide(self, graph: Graph, state: TrainingState) -> AgentDecision | None:
        if state.step < self.min_steps:
            return None
        if not self._ready_to_act(state):
            return None
        if not state.query("can_recover"):
            self._mark_no_action(state)
            return None
        series = state.metric_history(self.metric)
        if series is None or len(series) < 2:
            self._mark_no_action(state)
            return None
        previous = series[-2][1]
        latest = series[-1][1]
        if not isfinite(latest) or not isfinite(previous):
            # NaN/inf reward is itself a collapse worth rolling back.
            drop = float("inf")
        else:
            drop = previous - latest  # positive = reward decreased
        threshold = self.max_drop * abs(previous) if self.relative else self.max_drop
        if drop <= threshold:
            self._mark_no_action(state)
            return None
        self._mark_deciding(state)
        return AgentDecision(
            action="restore_checkpoint",
            reason=f"reward collapsed from {previous:.4f} to {latest:.4f} (drop={drop:.4f})",
            payload={"metric": self.metric, "previous": float(previous), "latest": float(latest), "drop": float(drop)},
        )

    def apply(self, graph: Graph, mutations: MutationProvider, decision: AgentDecision) -> None:
        restored = mutations.restore_latest_checkpoint()
        if restored:
            mutations.mark_recovered()
            self._mark_action_applied(mutations, "restore_checkpoint")
            mutations.set_diagnostic("reward_collapse_rollback", dict(decision.payload))

    def plan(self, goal: Goal) -> dict[str, Any]:
        return {
            **self._stateful_plan(),
            "agent": self.name,
            "goal_metric": goal.primary_metric,
            "strategy": "rollback checkpoint when reward drops sharply",
            "actions": ["restore_checkpoint"],
            "metric": self.metric,
            "max_drop": self.max_drop,
            "relative": self.relative,
            "min_steps": self.min_steps,
        }


class EntropyCollapseAgent(StatefulAgent):
    """Warn and adjust when policy entropy collapses toward zero.

    In RL training, policy entropy measures exploration. When entropy collapses
    to near zero, the policy has become deterministic — it always takes the
    same action. This is a common failure mode in PPO/GRPO where the policy
    can "lock in" to a suboptimal action.

    This agent can:
    1. Emit a diagnostic warning when entropy drops below a threshold.
    2. Optionally increase the entropy coefficient (if the training loop
       supports it via the ``entropy_coefficient`` optimization key).
    3. Optionally reduce the learning rate to slow the collapse.

    The agent reads ``entropy`` from the metrics layer (or a custom metric name).
    """

    name = "entropy-collapse-agent"

    def __init__(
        self,
        *,
        min_entropy: float = 0.01,
        metric: str = "entropy",
        reduce_lr: bool = True,
        lr_reduce_factor: float = 0.5,
        min_lr: float = 1e-7,
        boost_entropy_coeff: bool = False,
        entropy_coeff_boost: float = 0.01,
        cooldown_steps: int = 3,
    ) -> None:
        if min_entropy < 0:
            raise ValueError("EntropyCollapseAgent.min_entropy must be non-negative.")
        super().__init__(cooldown_steps=cooldown_steps)
        self.min_entropy = min_entropy
        self.metric = metric
        self.reduce_lr = reduce_lr
        self.lr_reduce_factor = lr_reduce_factor
        self.min_lr = min_lr
        self.boost_entropy_coeff = boost_entropy_coeff
        self.entropy_coeff_boost = entropy_coeff_boost
        self._set_checkpoint_config({
            "min_entropy": min_entropy,
            "metric": metric,
            "reduce_lr": reduce_lr,
            "lr_reduce_factor": lr_reduce_factor,
            "min_lr": min_lr,
            "boost_entropy_coeff": boost_entropy_coeff,
            "entropy_coeff_boost": entropy_coeff_boost,
            "cooldown_steps": self.cooldown_steps,
        })

    def observe(self, state: TrainingState) -> None:
        """Read the current entropy from state metrics."""
        self._entropy = state.metric(self.metric)

    def decide(self, graph: Graph, state: TrainingState) -> AgentDecision | None:
        if not self._ready_to_act(state):
            return None
        entropy = self._entropy
        if entropy is None or not isinstance(entropy, (int, float)) or isinstance(entropy, bool):
            self._mark_no_action(state)
            return None
        entropy = float(entropy)
        if not isfinite(entropy) or entropy >= self.min_entropy:
            self._mark_no_action(state)
            return None

        payload: dict[str, Any] = {"entropy": entropy, "min_entropy": self.min_entropy}

        # Optionally reduce learning rate
        if self.reduce_lr:
            current_lr = state.learning_rate
            if current_lr is not None and current_lr > self.min_lr:
                next_lr = max(self.min_lr, float(current_lr) * self.lr_reduce_factor)
                payload["learning_rate"] = next_lr

        # Optionally boost entropy coefficient
        if self.boost_entropy_coeff:
            current_coeff = state.optimization.get("entropy_coefficient")
            if current_coeff is not None and isinstance(current_coeff, (int, float)):
                payload["entropy_coefficient"] = float(current_coeff) + self.entropy_coeff_boost
            else:
                payload["entropy_coefficient"] = self.entropy_coeff_boost

        # Determine action name based on what we're doing
        if payload.get("learning_rate") is not None:
            action = "adjust_learning_rate"
        elif payload.get("entropy_coefficient") is not None:
            action = "adjust_entropy_coefficient"
        else:
            action = "entropy_warning"

        self._mark_deciding(state)
        return AgentDecision(
            action=action,
            reason=f"policy entropy {entropy:.6f} collapsed below minimum {self.min_entropy:.6f}",
            payload=payload,
        )

    def apply(self, graph: Graph, mutations: MutationProvider, decision: AgentDecision) -> None:
        if "learning_rate" in decision.payload:
            mutations.set_learning_rate(float(decision.payload["learning_rate"]))
        if "entropy_coefficient" in decision.payload:
            coeff = float(decision.payload["entropy_coefficient"])
            mutations.set_entropy_coefficient(coeff)
        self._mark_action_applied(mutations, decision.action)
        mutations.set_diagnostic("entropy_collapse_action", dict(decision.payload))

    def plan(self, goal: Goal) -> dict[str, Any]:
        return {
            **self._stateful_plan(),
            "agent": self.name,
            "goal_metric": goal.primary_metric,
            "strategy": "adjust training when policy entropy collapses",
            "actions": ["adjust_learning_rate", "adjust_entropy_coefficient", "entropy_warning"],
            "min_entropy": self.min_entropy,
            "metric": self.metric,
            "reduce_lr": self.reduce_lr,
            "boost_entropy_coeff": self.boost_entropy_coeff,
        }
