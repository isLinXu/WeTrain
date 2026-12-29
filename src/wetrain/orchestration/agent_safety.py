"""Safety agents — re-export shim over focused sub-modules.

The safety agents are split by responsibility:

- ``safety_guards``: defensive reactions to instability
  (:class:`GradientHealthAgent`, :class:`GradientExplosionGuard`,
  :class:`LossSpikeRollbackAgent`).
- ``safety_policies``: LR scheduling / stopping policies
  (:class:`WarmupLRAgent`, :class:`EarlyStoppingAgent`,
  :class:`PlateauLRDecayAgent`).

This module preserves the historical ``wetrain.agent_safety`` import surface.
"""

from __future__ import annotations

from ..governance.safety_guards import GradientExplosionGuard, GradientHealthAgent, LossSpikeRollbackAgent
from ..governance.safety_policies import EarlyStoppingAgent, PlateauLRDecayAgent, WarmupLRAgent

__all__ = [
    "EarlyStoppingAgent",
    "GradientExplosionGuard",
    "GradientHealthAgent",
    "LossSpikeRollbackAgent",
    "PlateauLRDecayAgent",
    "WarmupLRAgent",
]
