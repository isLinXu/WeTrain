from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

import torch
from torch import nn


@runtime_checkable
class LossStrategy(Protocol):
    """Compute an unreduced (per-sample) loss for a batch.

    The strategy returns a loss tensor that the runtime then normalizes to the
    batch dimension before applying sample weights. Implementations should avoid
    reducing across the batch so hard-sample weighting can act per example.
    """

    def per_sample_loss(
        self,
        loss_fn: nn.Module,
        predictions: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor: ...


@runtime_checkable
class ReducingLossStrategy(LossStrategy, Protocol):
    """Optional scalar reduction contract, before spatial/token axes are lost.

    ``losses`` is the original strategy output; ``sample_weights`` is a detached
    batch vector. Legacy strategies without this method retain batch-mean
    reduction. Custom tasks can define masks and normalization here.
    """

    def reduce_loss(
        self,
        loss_fn: nn.Module,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        losses: torch.Tensor,
        sample_weights: torch.Tensor,
    ) -> torch.Tensor: ...


class DefaultLossStrategy:
    """Unreduced loss plus explicit scalar normalization for native criteria.

    Sample weights multiply the numerator without changing the native
    denominator. ``reduction='none'`` retains the historical element mean;
    a managed step requires a scalar objective. Nonstandard loss definitions
    should supply a custom ``ReducingLossStrategy``.
    """

    def per_sample_loss(
        self,
        loss_fn: Any,
        predictions: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        original_reduction = getattr(loss_fn, "reduction", None)
        if isinstance(original_reduction, str) and original_reduction != "none":
            try:
                loss_fn.reduction = "none"
                loss = loss_fn(predictions, targets)
            finally:
                loss_fn.reduction = original_reduction
        else:
            loss = loss_fn(predictions, targets)

        if not isinstance(loss, torch.Tensor):
            loss = torch.as_tensor(loss, device=predictions.device, dtype=predictions.dtype)
        return loss

    def reduce_loss(
        self,
        loss_fn: nn.Module,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        losses: torch.Tensor,
        sample_weights: torch.Tensor,
    ) -> torch.Tensor:
        if losses.ndim == 0:
            # Opaque scalar criteria cannot expose individual examples. Preserve
            # the existing scalar/batch-weight behavior rather than invent axes.
            return losses * sample_weights.mean()
        if losses.shape[0] != sample_weights.numel():
            raise ValueError("Loss reduction requires the batch dimension first; provide a custom reduce_loss")
        weighted = losses * sample_weights.reshape((-1,) + (1,) * (losses.ndim - 1))
        reduction = getattr(loss_fn, "reduction", "mean")
        if reduction == "sum":
            return weighted.sum()
        if reduction == "batchmean":
            return weighted.sum() / sample_weights.numel()
        index_loss = isinstance(loss_fn, nn.NLLLoss) or (
            isinstance(loss_fn, nn.CrossEntropyLoss) and targets.shape != predictions.shape
        )
        if reduction == "mean" and index_loss:
            valid = targets != loss_fn.ignore_index
            class_weights = loss_fn.weight
            if class_weights is None:
                denominator = valid.sum()
            elif isinstance(class_weights, torch.Tensor):
                denominator = class_weights[targets[valid]].sum()
            else:
                raise TypeError("Class weights must be a Tensor or None")
            if denominator.item() == 0:
                if not bool(torch.all(sample_weights == 1)):
                    raise ValueError("Cannot weight a loss with zero native normalization denominator")
                # All-ignored CE has NaN loss but zero gradients in PyTorch.
                # 0/0 applied to unreduced losses would instead create NaN grads.
                native: torch.Tensor = loss_fn(predictions, targets)
                return native
            return weighted.sum() / denominator
        return weighted.mean()


class CallableLossStrategy:
    """Adapt a user callable ``fn(loss_fn, predictions, targets) -> Tensor``."""

    def __init__(self, fn: Any) -> None:
        self._fn = fn

    def per_sample_loss(
        self,
        loss_fn: nn.Module,
        predictions: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        loss = self._fn(loss_fn, predictions, targets)
        if not isinstance(loss, torch.Tensor):
            loss = torch.as_tensor(loss, device=predictions.device, dtype=predictions.dtype)
        return loss


class ClippedLossStrategy(DefaultLossStrategy):
    """Per-sample loss strategy that clamps outlier losses to ``max_loss``.

    Useful for noisy-label SFT or RLVR batches where a single extreme example
    would otherwise dominate the gradient norm.
    """

    def __init__(self, *, max_loss: float = 10.0, min_loss: float | None = None) -> None:
        if max_loss <= 0.0:
            raise ValueError("ClippedLossStrategy.max_loss must be > 0")
        if min_loss is not None and min_loss > max_loss:
            raise ValueError("ClippedLossStrategy.min_loss must be <= max_loss")
        self.max_loss = float(max_loss)
        self.min_loss = float(min_loss) if min_loss is not None else None

    def per_sample_loss(
        self,
        loss_fn: Any,
        predictions: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        losses = super().per_sample_loss(loss_fn, predictions, targets)
        if self.min_loss is not None:
            return losses.clamp(min=self.min_loss, max=self.max_loss)
        return losses.clamp(max=self.max_loss)


class FocalWeightedLossStrategy(DefaultLossStrategy):
    """Focal-modulated per-sample loss: ``(1 - exp(-loss))**gamma * loss``.

    Down-weights already-mastered low-loss samples so optimization focuses on
    harder examples. Assumes non-negative unreduced losses (e.g., CE / BCE).
    """

    def __init__(self, *, gamma: float = 2.0) -> None:
        if gamma < 0.0:
            raise ValueError("FocalWeightedLossStrategy.gamma must be >= 0")
        self.gamma = float(gamma)

    def per_sample_loss(
        self,
        loss_fn: Any,
        predictions: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        losses = super().per_sample_loss(loss_fn, predictions, targets)
        if self.gamma == 0.0:
            return losses
        safe = losses.detach().clamp(min=0.0)
        modulator = (1.0 - torch.exp(-safe)).clamp(min=0.0, max=1.0).pow(self.gamma)
        return modulator * losses
