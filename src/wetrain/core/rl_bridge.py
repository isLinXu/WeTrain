"""RL training supervision bridge for WeTrain.

This module provides a specialized bridge for Reinforcement Learning training loops
(PPO, GRPO, DAPO, etc.) where WeTrain agents supervise RL-specific signals such as
KL divergence, reward collapse, and policy entropy.

The bridge follows the same pattern as :class:`GenericTrainingBridge` but adds
RL-specific state layers and convenience methods.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from .bridge import BridgeStepResult, GenericTrainingBridge


@dataclass
class RLStepMetrics:
    """Convenience container for common RL step metrics.

    Users can pass this to :meth:`RLTrainingBridge.observe_rl_step` instead of
    building the raw metrics/optimization/diagnostics dicts manually.
    """

    reward: float | None = None
    """Mean episode reward or mean reward score."""

    kl_divergence: float | None = None
    """KL divergence between current and reference policy."""

    entropy: float | None = None
    """Policy entropy (higher = more exploration)."""

    loss: float | None = None
    """Total RL loss (policy loss + value loss + auxiliary)."""

    policy_loss: float | None = None
    """Policy (actor) loss component."""

    value_loss: float | None = None
    """Value (critic) loss component."""

    learning_rate: float | None = None
    """Current learning rate."""

    clip_ratio: float | None = None
    """Mean PPO clip ratio (fraction of clipped tokens)."""

    advantage_mean: float | None = None
    """Mean advantage value."""

    def to_metrics(self) -> dict[str, Any]:
        """Convert to the ``metrics`` dict expected by the bridge."""
        result: dict[str, Any] = {}
        if self.reward is not None:
            result["reward"] = self.reward
        if self.kl_divergence is not None:
            result["kl_divergence"] = self.kl_divergence
        if self.entropy is not None:
            result["entropy"] = self.entropy
        if self.loss is not None:
            result["loss"] = self.loss
        if self.policy_loss is not None:
            result["policy_loss"] = self.policy_loss
        if self.value_loss is not None:
            result["value_loss"] = self.value_loss
        if self.clip_ratio is not None:
            result["clip_ratio"] = self.clip_ratio
        if self.advantage_mean is not None:
            result["advantage_mean"] = self.advantage_mean
        return result

    def to_optimization(self) -> dict[str, Any]:
        """Convert to the ``optimization`` dict expected by the bridge."""
        result: dict[str, Any] = {}
        if self.learning_rate is not None:
            result["learning_rate"] = self.learning_rate
        return result


@dataclass
class RLTrainingBridge(GenericTrainingBridge):
    """A bridge specialized for RL training loops.

    Extends :class:`GenericTrainingBridge` with RL-specific convenience methods
    and default metric names. The bridge works with any RL algorithm (PPO, GRPO,
    DAPO, etc.) — it does not own the training loop, it only observes and
    supervises.

    Usage::

        bridge = (
            Experiment("rl-run")
            .model("policy", ...)
            .optimizer("adam", learning_rate=0.0001)
            .goal(primary_metric="loss", direction="min", target=0.1, max_steps=1000)
            .agent(KLDivergenceGuard(max_kl=0.1))
            .agent(RewardCollapseRollbackAgent(max_drop=0.5))
            .agent(EntropyCollapseAgent(min_entropy=0.01))
            .bridge(cls=RLTrainingBridge)
        )

        for step in range(1, bridge.goal.max_steps + 1):
            metrics = train_rl_step(...)
            result = bridge.observe_rl_step(
                step=step,
                reward=metrics["reward"],
                kl_divergence=metrics["kl"],
                entropy=metrics["entropy"],
                loss=metrics["loss"],
            )
            if result.should_stop:
                break

        final = bridge.finish()
    """

    rl_metric_prefix: str = ""
    """Optional prefix for RL metrics in the state (e.g. 'rl_')."""

    def observe_rl_step(
        self,
        rl_metrics: RLStepMetrics | None = None,
        *,
        step: int | None = None,
        epoch: int | None = None,
        reward: float | None = None,
        kl_divergence: float | None = None,
        entropy: float | None = None,
        loss: float | None = None,
        policy_loss: float | None = None,
        value_loss: float | None = None,
        learning_rate: float | None = None,
        clip_ratio: float | None = None,
        advantage_mean: float | None = None,
        extra_metrics: Mapping[str, Any] | None = None,
        extra_optimization: Mapping[str, Any] | None = None,
        extra_diagnostics: Mapping[str, Any] | None = None,
        agents: list[Any] | None = None,
        run_agents: bool = True,
        save_checkpoint: bool = True,
    ) -> BridgeStepResult:
        """Report one RL training step with RL-specific convenience parameters.

        This is a convenience wrapper around :meth:`observe_step` that maps
        RL-specific keyword arguments to the correct state layers. You can also
        pass an :class:`RLStepMetrics` object instead of individual kwargs.
        """
        # Build metrics from explicit kwargs or RLStepMetrics
        if rl_metrics is None:
            rl_metrics = RLStepMetrics(
                reward=reward,
                kl_divergence=kl_divergence,
                entropy=entropy,
                loss=loss,
                policy_loss=policy_loss,
                value_loss=value_loss,
                learning_rate=learning_rate,
                clip_ratio=clip_ratio,
                advantage_mean=advantage_mean,
            )

        metrics = rl_metrics.to_metrics()
        if extra_metrics:
            metrics.update(extra_metrics)

        # Apply prefix if configured
        if self.rl_metric_prefix:
            metrics = {f"{self.rl_metric_prefix}{k}": v for k, v in metrics.items()}

        optimization = rl_metrics.to_optimization()
        if extra_optimization:
            optimization.update(extra_optimization)

        diagnostics: dict[str, Any] = {}
        if extra_diagnostics:
            diagnostics.update(extra_diagnostics)

        return self.observe_step(
            step=step,
            epoch=epoch,
            metrics=metrics,
            optimization=optimization,
            diagnostics=diagnostics,
            agents=agents,
            run_agents=run_agents,
            save_checkpoint=save_checkpoint,
        )

    def rl_metric(self, name: str) -> float | None:
        """Read an RL metric from the current state, respecting the prefix."""
        key = f"{self.rl_metric_prefix}{name}" if self.rl_metric_prefix else name
        return self.state.metric(key)
