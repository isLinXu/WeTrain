"""Standardized auxiliary-loss aggregation interface.

Modules that produce auxiliary losses (e.g. MoE load-balancing, contrastive
regularizers, knowledge-distillation intermediaries) can implement the
``AuxiliaryLossProvider`` protocol.  The ``AuxiliaryLossAggregator`` collects
them from a model tree and adds them to the primary training loss with
configurable weights.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import torch
from torch import nn

# ---------------------------------------------------------------------------
# Protocol
# ---------------------------------------------------------------------------

@runtime_checkable
class AuxiliaryLossProvider(Protocol):
    """Protocol for modules that produce auxiliary losses.

    Any ``nn.Module`` that implements ``auxiliary_losses() -> dict[str, Tensor]``
    is automatically picked up by the aggregator during the forward pass.
    """

    def auxiliary_losses(self) -> dict[str, torch.Tensor]: ...


# ---------------------------------------------------------------------------
# Aggregator
# ---------------------------------------------------------------------------

@dataclass
class AuxiliaryLossAggregator:
    """Collect and weight auxiliary losses from a model tree.

    Usage::

        aggregator = AuxiliaryLossAggregator(weights={"load_balance": 0.01})
        aux_total, aux_details = aggregator.collect(model)
        total_loss = primary_loss + aux_total
    """

    weights: dict[str, float] = field(default_factory=dict)
    default_weight: float = 0.1

    def collect(self, model: nn.Module) -> tuple[torch.Tensor, dict[str, float]]:
        """Walk *model*'s module tree and aggregate auxiliary losses.

        Returns
        -------
        total : Tensor
            Weighted sum of all auxiliary losses (scalar, detached-friendly).
        details : dict[str, float]
            Per-loss name → weighted value mapping for logging.
        """
        aux_total = torch.tensor(0.0, device=_model_device(model))
        details: dict[str, float] = {}

        for module in model.modules():
            if not isinstance(module, AuxiliaryLossProvider):
                continue
            try:
                losses = module.auxiliary_losses()
            except Exception:  # noqa: BLE001
                continue
            if not isinstance(losses, dict):
                continue
            for name, value in losses.items():
                if not isinstance(value, torch.Tensor) or value.ndim != 0:
                    continue
                weight = self.weights.get(name, self.default_weight)
                weighted = float(value.detach().item()) * weight
                details[name] = details.get(name, 0.0) + weighted
                aux_total = aux_total + value * weight

        return aux_total, details

    def collect_from_outputs(
        self,
        outputs: dict[str, Any],
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Aggregate auxiliary losses already stored in step outputs.

        This is the Bridge-friendly path: external frameworks can place
        ``auxiliary_losses`` in their step-output dict and the aggregator
        picks them up without needing model-tree traversal.
        """
        aux_total = torch.tensor(0.0)
        details: dict[str, float] = {}

        raw = outputs.get("auxiliary_losses")
        if raw is None:
            return aux_total, details
        if not isinstance(raw, dict):
            return aux_total, details

        for name, value in raw.items():
            if isinstance(value, torch.Tensor):
                weight = self.weights.get(name, self.default_weight)
                weighted = float(value.detach().item()) * weight
                details[name] = details.get(name, 0.0) + weighted
                aux_total = aux_total + value * weight
            elif isinstance(value, (int, float)):
                weight = self.weights.get(name, self.default_weight)
                weighted = float(value) * weight
                details[name] = details.get(name, 0.0) + weighted
                aux_total = aux_total + torch.tensor(float(value)) * weight

        return aux_total, details


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _implements_auxiliary_losses(module: nn.Module) -> bool:
    """Check whether *module* implements the AuxiliaryLossProvider protocol."""
    return hasattr(module, "auxiliary_losses") and callable(module.auxiliary_losses)


def _model_device(model: nn.Module) -> torch.device:
    """Best-effort device inference from model parameters."""
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cpu")


def has_auxiliary_losses(model: nn.Module) -> bool:
    """Return True if any submodule implements ``auxiliary_losses()``."""
    return any(_implements_auxiliary_losses(m) for m in model.modules())


def collect_auxiliary_losses(
    model: nn.Module,
    *,
    weights: dict[str, float] | None = None,
    default_weight: float = 0.1,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Convenience wrapper around :class:`AuxiliaryLossAggregator`."""
    aggregator = AuxiliaryLossAggregator(
        weights=weights or {},
        default_weight=default_weight,
    )
    return aggregator.collect(model)
