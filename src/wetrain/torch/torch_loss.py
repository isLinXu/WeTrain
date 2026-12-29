"""Loss computation and sample weighting utilities for TorchRuntimeAdapter."""

from __future__ import annotations

from typing import Any

import torch

from .loss_strategy import ReducingLossStrategy


class TorchLossMixin:
    """Mixin for loss computation and sample weighting."""

    def _per_sample_loss(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        loss = self._loss_strategy.per_sample_loss(self.components.loss_fn, predictions, targets)
        return self._reduce_to_batch(loss, int(predictions.shape[0]))

    def _compute_weighted_loss(
        self, predictions: torch.Tensor, targets: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        losses = self._loss_strategy.per_sample_loss(self.components.loss_fn, predictions, targets)
        per_sample = self._reduce_to_batch(losses, int(predictions.shape[0]))
        weights = self._sample_weights(targets, per_sample_loss=per_sample, predictions=predictions)
        if isinstance(self._loss_strategy, ReducingLossStrategy):
            loss = self._loss_strategy.reduce_loss(self.components.loss_fn, predictions, targets, losses, weights)
        else:
            loss = (per_sample * weights).mean()
        if not isinstance(loss, torch.Tensor) or loss.ndim != 0:
            raise ValueError("Loss strategy reduce_loss must return a scalar Tensor")
        return loss, per_sample, weights

    def _sample_weights(
        self,
        targets: torch.Tensor,
        *,
        per_sample_loss: torch.Tensor | None = None,
        predictions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        reference = per_sample_loss if per_sample_loss is not None else targets
        batch_size = self._batch_size_for_weights(targets, per_sample_loss)

        if self.components.sample_weight_fn is not None:
            if predictions is None or per_sample_loss is None:
                raise ValueError("Custom sample_weight_fn requires predictions and per_sample_loss.")
            weights = self.components.sample_weight_fn(
                predictions.detach(),
                targets.detach(),
                per_sample_loss.detach(),
            )
            return self._coerce_weight_vector(weights, batch_size, reference)

        if per_sample_loss is not None:
            hardness = per_sample_loss.detach()
        else:
            hardness = targets.detach().float().abs()
        hardness_dtype = reference.dtype if torch.is_floating_point(reference) else torch.float32
        hardness = self._reduce_to_batch(hardness, batch_size).to(device=reference.device, dtype=hardness_dtype)
        weights = torch.ones_like(hardness)
        if self._hard_sample_weight == 1.0 or hardness.numel() == 0:
            return weights
        hard_mask = hardness > hardness.mean()
        weights = torch.where(hard_mask, torch.full_like(weights, self._hard_sample_weight), weights)
        return weights

    def _batch_size_for_weights(
        self,
        targets: torch.Tensor,
        per_sample_loss: torch.Tensor | None,
    ) -> int:
        if per_sample_loss is not None and per_sample_loss.ndim > 0:
            return int(per_sample_loss.shape[0])
        if targets.ndim > 0:
            return int(targets.shape[0])
        return 1

    def _reduce_to_batch(self, values: torch.Tensor, batch_size: int) -> torch.Tensor:
        if values.ndim == 0:
            return values.reshape(1).expand(batch_size)
        if values.shape[0] != batch_size:
            if values.numel() == batch_size:
                return values.reshape(batch_size)
            raise ValueError(
                f"Expected loss or sample weights with batch dimension {batch_size}, got shape {tuple(values.shape)}."
            )
        if values.ndim > 1:
            return values.reshape(batch_size, -1).mean(dim=1)
        return values.reshape(batch_size)

    def _coerce_weight_vector(
        self,
        weights: Any,
        batch_size: int,
        reference: torch.Tensor,
    ) -> torch.Tensor:
        if not isinstance(weights, torch.Tensor):
            weights = torch.as_tensor(weights, device=reference.device, dtype=reference.dtype)
        weights = weights.detach().to(device=reference.device, dtype=reference.dtype)
        return self._reduce_to_batch(weights, batch_size)
