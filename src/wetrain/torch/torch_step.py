"""Training step execution logic for TorchRuntimeAdapter.

Provides the core ``step()`` forward/backward pass and decomposed
sub-methods for testing and extensibility.
"""

from __future__ import annotations

from math import isfinite
from time import perf_counter
from typing import Any

import torch
from torch.utils.data.distributed import DistributedSampler

from .torch_utils import (
    _activation_mean,
    _batch_size,
    _clip_gradient_norm,
    _gradient_norm,
    _move_batch_to_device,
    _parameter_norm,
)


class TorchStepMixin:
    """Mixin for training step execution."""

    _amp_enabled: bool
    _last_inputs_are_floating: bool | None = None
    _iterator: Any = None
    _sampler_epoch: int = 0
    _completed_batches_in_iterator: int = 0

    def step(self, ctx: Any) -> dict[str, Any]:
        step_started = perf_counter()
        t_data_start = perf_counter()
        batch = self._next_batch()
        batch = _move_batch_to_device(batch, self.device)
        inputs, targets = self._split_batch(batch)
        t_data_end = perf_counter()
        batch_size = _batch_size(batch)
        work_units = self._work_units_for_step(batch_size)

        t_forward_start = perf_counter()
        self.components.model.train()
        self.components.optimizer.zero_grad(set_to_none=True)
        parameter_norm_before = _parameter_norm(self.components.model.parameters())
        try:
            predictions, loss, per_sample_loss, sample_weights, aux_details = self._forward_pass(inputs, targets)
        except Exception:  # noqa: BLE001
            if not self._amp_enabled:
                raise
            # Preserve AMP fallback while using the same differentiable loss
            # path in both precisions. Never retry ordinary non-AMP failures.
            self._amp_enabled = False
            predictions, loss, per_sample_loss, sample_weights, aux_details = self._forward_pass(inputs, targets)
        t_forward_end = perf_counter()
        if self._is_deepspeed_model():
            t_backward_start = perf_counter()
            self.components.model.backward(loss)
            t_backward_end = perf_counter()
            t_optimizer_start = perf_counter()
            self.components.model.step()
            self._enforce_learning_rate_floor()
            t_optimizer_end = perf_counter()
            optimizer_elapsed_ms = (t_optimizer_end - t_optimizer_start) * 1000.0
            grad_norm = _gradient_norm(self._mutable_model().parameters())
            grad_norm_after_clip = grad_norm
        else:
            t_backward_start = perf_counter()
            loss.backward()
            t_backward_end = perf_counter()

            grad_norm = _gradient_norm(self.components.model.parameters())
            if self.components.max_grad_norm is not None:
                _clip_gradient_norm(
                    self._mutable_model().parameters(),
                    self.components.max_grad_norm,
                    total_norm=grad_norm,
                )
                grad_norm_after_clip = _gradient_norm(self.components.model.parameters())
            else:
                grad_norm_after_clip = grad_norm

            t_optimizer_start = perf_counter()
            self.components.optimizer.step()
            t_optimizer_end = perf_counter()
            optimizer_elapsed_ms = (t_optimizer_end - t_optimizer_start) * 1000.0

        t_metric_start = perf_counter()
        with torch.no_grad():
            mean_prediction = float(predictions.detach().mean().item())
            mean_target = float(targets.detach().float().mean().item())
            loss_value = float(loss.detach().item())
        t_metric_end = perf_counter()

        metric_sync_active = self.metric_sync_active()
        loss_value_local = loss_value
        grad_norm_local = grad_norm
        if metric_sync_active:
            loss_value = self._all_reduce_mean(loss_value_local)
            grad_norm = self._all_reduce_mean(grad_norm_local)
            grad_norm_after_clip = self._all_reduce_mean(grad_norm_after_clip)

        scheduler_elapsed_ms = 0.0
        if not self._is_deepspeed_model():
            t_scheduler_start = perf_counter()
            if self.components.scheduler is not None:
                scheduler_metric = loss_value
                if (
                    isinstance(self.components.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau)
                    and self._distributed_active()
                    and not metric_sync_active
                ):
                    # Plateau scheduling changes optimizer state, so it must
                    # stay rank-consistent even when metric reporting is local.
                    scheduler_metric = self._all_reduce_mean(loss_value_local)
                self._step_scheduler(scheduler_metric)
            self._enforce_learning_rate_floor()
            scheduler_elapsed_ms = (perf_counter() - t_scheduler_start) * 1000.0

        step_latency_ms = (perf_counter() - step_started) * 1000.0
        parameter_norm_after = _parameter_norm(self.components.model.parameters())
        throughput = work_units / max(step_latency_ms / 1000.0, 1e-9)

        latency_breakdown = {
            "data_loading_ms": (t_data_end - t_data_start) * 1000.0,
            "forward_ms": (t_forward_end - t_forward_start) * 1000.0,
            "backward_ms": (t_backward_end - t_backward_start) * 1000.0,
            "optimizer_ms": optimizer_elapsed_ms + scheduler_elapsed_ms,
            "metric_collection_ms": (t_metric_end - t_metric_start) * 1000.0,
            "total_ms": step_latency_ms,
        }

        return {
            "metrics": {
                "loss": loss_value,
                "gradient_norm": grad_norm,
                "gradient_norm_after_clip": grad_norm_after_clip,
                "parameter_norm": parameter_norm_after,
                "trainable_parameter_count": float(self.trainable_parameter_count()),
                "adapter_parameter_count": float(self.adapter_parameter_count()),
                "step_latency_ms": step_latency_ms,
                "throughput_samples_per_sec": throughput,
                "data_loading_ms": latency_breakdown["data_loading_ms"],
                "forward_ms": latency_breakdown["forward_ms"],
                "backward_ms": latency_breakdown["backward_ms"],
                "optimizer_ms": latency_breakdown["optimizer_ms"],
                "metric_collection_ms": latency_breakdown["metric_collection_ms"],
            },
            "optimization": {
                "loss": loss_value,
                "gradient_norm": grad_norm,
                "gradient_norm_after_clip": grad_norm_after_clip,
                "learning_rate": float(self.components.optimizer.param_groups[0]["lr"]),
                "max_grad_norm": self.components.max_grad_norm,
                "scheduler_last_lr": self.scheduler_last_lr(),
                "parameter_norm": parameter_norm_after,
                "parameter_update_magnitude": abs(parameter_norm_after - parameter_norm_before),
            },
            "representation": {
                "activation_abs_mean": _activation_mean(predictions),
                "prediction_target_gap": abs(mean_prediction - mean_target),
            },
            "runtime": {
                "device": str(self.device),
                "batch_size": float(batch_size),
                "optimizer_param_groups": float(len(self.components.optimizer.param_groups)),
                "scheduler_enabled": float(self.components.scheduler is not None),
                "active_adapter_count": float(len(self._active_adapters)),
                "step_latency_ms": step_latency_ms,
                "throughput_samples_per_sec": throughput,
                "amp_enabled": float(self._amp_enabled),
                "compile_enabled": float(self._compile_enabled),
                "amp_requested": float(self._amp_requested),
                "compile_requested": float(self._compile_requested),
                "distributed_requested": float(self.execution.distributed_requested()),
                "distributed_supported": float(self._distributed_supported),
                "world_size": float(self.execution.world_size),
                "rank": float(self.execution.rank),
                "model_dtype": str(next(self.components.model.parameters()).dtype),
                "scheduler_name": self.scheduler_name(),
            },
            "data": {
                "target_abs_mean": abs(mean_target),
                "input_abs_mean": float(inputs.detach().float().abs().mean().item()),
                "difficulty_scale": float(self._difficulty_scale),
                "hard_sample_weight": float(self._hard_sample_weight),
                "mean_sample_weight": float(sample_weights.detach().mean().item()),
                "work_units": work_units,
                "work_unit_name": "samples",
            },
            "diagnostics": {
                "auxiliary_losses": aux_details,
                "batch_size": batch_size,
                "device": str(self.device),
                "mean_prediction": mean_prediction,
                "mean_target": mean_target,
                "max_grad_norm": self.components.max_grad_norm,
                "frozen_parameter_names": self.frozen_parameter_names(),
                "active_adapters": dict(self._active_adapters),
                "difficulty_scale": float(self._difficulty_scale),
                "mean_sample_weight": float(sample_weights.detach().mean().item()),
                "step_latency_ms": step_latency_ms,
                "throughput_samples_per_sec": throughput,
                "amp_enabled": self._amp_enabled,
                "compile_enabled": self._compile_enabled,
                "amp_requested": self._amp_requested,
                "compile_requested": self._compile_requested,
                "distributed_requested": self.execution.distributed_requested(),
                "distributed_supported": self._distributed_supported,
                "world_size": self.execution.world_size,
                "rank": self.execution.rank,
                "model_dtype": str(next(self.components.model.parameters()).dtype),
                "scheduler_name": self.scheduler_name(),
                "scheduler_last_lr": self.scheduler_last_lr(),
                "distributed_metric_sync": metric_sync_active,
                "distributed_local_metrics": (
                    {"loss": loss_value_local, "gradient_norm": grad_norm_local}
                    if metric_sync_active
                    else {}
                ),
                "latency_breakdown": latency_breakdown,
            },
        }

    def _step_scheduler(self, metric: float) -> None:
        """Advance standard schedulers, supplying the synchronized loss when required."""
        scheduler = self.components.scheduler
        if scheduler is None:
            return
        if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            if isfinite(metric):
                scheduler.step(metric)
            return
        scheduler.step()

    def _restart_dataloader_iterator(self, *, advance_epoch: bool = False) -> None:
        loader = self.components.dataloader
        # With an explicit BatchSampler, DataLoader.sampler may be an unused
        # SequentialSampler. Follow the sampler that actually supplies indices.
        batch_sampler = getattr(loader, "batch_sampler", None)
        sampler = getattr(batch_sampler, "sampler", getattr(loader, "sampler", None))
        epoch = self._sampler_epoch
        if isinstance(sampler, DistributedSampler):
            epoch = self._sampler_epoch + 1 if advance_epoch else sampler.epoch
            # Worker iterators prefetch immediately (including persistent-worker
            # reset). Setting epoch after iter(loader) is already too late.
            sampler.set_epoch(epoch)
        iterator = iter(loader)
        self._iterator = iterator
        self._completed_batches_in_iterator = 0
        # Commit only after iterator construction succeeds so a retry does not
        # skip an epoch. Ordinary weight restore restarts the caller-configured
        # epoch; the opt-in worker replay path supplies its saved epoch explicitly.
        self._sampler_epoch = epoch

    def _next_batch(self) -> Any:
        try:
            batch = next(self._iterator)
        except StopIteration:
            self._restart_dataloader_iterator(advance_epoch=True)
            batch = next(self._iterator)
        self._completed_batches_in_iterator += 1
        return batch

    def _split_batch(self, batch: Any) -> tuple[torch.Tensor, torch.Tensor]:
        if isinstance(batch, (list, tuple)) and len(batch) == 2:
            return batch[0], batch[1]
        if isinstance(batch, dict) and "inputs" in batch and "targets" in batch:
            return batch["inputs"], batch["targets"]
        raise ValueError("Expected batch to be `(inputs, targets)` or a dict with `inputs` and `targets`.")

    def _autocast_context(self) -> Any:
        if not self._amp_enabled:
            return torch.autocast(device_type=self.device.type, enabled=False)
        dtype = torch.bfloat16 if self.device.type == "cpu" else torch.float16
        return torch.autocast(device_type=self.device.type, dtype=dtype, enabled=True)

    # ------------------------------------------------------------------
    # Decomposed step methods (for testing and extensibility)
    # ------------------------------------------------------------------

    def _forward_pass(
        self,
        inputs: torch.Tensor,
        targets: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        """Run forward pass and compute loss, returning intermediate values."""
        self._last_inputs_are_floating = bool(torch.is_floating_point(inputs))
        if self._last_inputs_are_floating:
            inputs = inputs * self._difficulty_scale

        self.components.model.train()
        aux_details: dict[str, Any] = {}

        with self._autocast_context():
            predictions = self.components.model(inputs)
            loss, per_sample_loss, sample_weights = self._compute_weighted_loss(predictions, targets)

            from .auxiliary_losses import AuxiliaryLossAggregator

            auxiliary, aux_details = AuxiliaryLossAggregator(
                weights=self.components.auxiliary_loss_weights or {},
                default_weight=self.components.auxiliary_loss_default_weight,
            ).collect(self._mutable_model())
            loss = loss + auxiliary

        return predictions, loss, per_sample_loss, sample_weights, aux_details

    def _backward_pass(self, loss: torch.Tensor) -> None:
        """Run backward pass and optimizer step."""
        if self._is_deepspeed_model():
            self.components.model.backward(loss)
            self.components.model.step()
            self._enforce_learning_rate_floor()
            return
        self.components.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self.components.optimizer.step()
        if self.components.scheduler is not None:
            metric = float(loss.detach().item())
            if (
                isinstance(self.components.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau)
                and self._distributed_active()
            ):
                metric = self._all_reduce_mean(metric)
            self._step_scheduler(metric)
        self._enforce_learning_rate_floor()

    def _collect_metrics(
        self,
        *,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        inputs: torch.Tensor,
        loss: torch.Tensor,
        per_sample_loss: torch.Tensor,
        sample_weights: torch.Tensor,
        aux_details: dict[str, Any],
        batch_size: int,
        step_latency_ms: float,
        parameter_norm_before: float,
    ) -> dict[str, Any]:
        """Collect all metric layers after a training step."""
        parameter_norm_after = _parameter_norm(self.components.model.parameters())
        grad_norm = _gradient_norm(self.components.model.parameters())

        with torch.no_grad():
            mean_prediction = float(predictions.detach().mean().item())
            mean_target = float(targets.detach().float().mean().item())
        loss_value = float(loss.detach().item())
        work_units = self._work_units_for_step(batch_size)

        metric_sync_active = self.metric_sync_active()
        if metric_sync_active:
            loss_value = self._all_reduce_mean(loss_value)
            grad_norm = self._all_reduce_mean(grad_norm)

        throughput = work_units / max(step_latency_ms / 1000.0, 1e-9)

        return {
            "metrics": {
                "loss": loss_value,
                "gradient_norm": grad_norm,
                "parameter_norm": parameter_norm_after,
                "trainable_parameter_count": float(self.trainable_parameter_count()),
                "adapter_parameter_count": float(self.adapter_parameter_count()),
                "step_latency_ms": step_latency_ms,
                "throughput_samples_per_sec": throughput,
            },
            "optimization": {
                "loss": loss_value,
                "gradient_norm": grad_norm,
                "learning_rate": float(self.components.optimizer.param_groups[0]["lr"]),
                "scheduler_last_lr": self.scheduler_last_lr(),
                "parameter_norm": parameter_norm_after,
                "parameter_update_magnitude": abs(parameter_norm_after - parameter_norm_before),
            },
            "representation": {
                "activation_abs_mean": _activation_mean(predictions),
                "prediction_target_gap": abs(mean_prediction - mean_target),
            },
            "runtime": {
                "device": str(self.device),
                "batch_size": float(batch_size),
                "optimizer_param_groups": float(len(self.components.optimizer.param_groups)),
                "scheduler_enabled": float(self.components.scheduler is not None),
                "active_adapter_count": float(len(self._active_adapters)),
                "step_latency_ms": step_latency_ms,
                "throughput_samples_per_sec": throughput,
                "amp_enabled": float(self._amp_enabled),
                "compile_enabled": float(self._compile_enabled),
                "amp_requested": float(self._amp_requested),
                "compile_requested": float(self._compile_requested),
                "distributed_requested": float(self.execution.distributed_requested()),
                "distributed_supported": float(self._distributed_supported),
                "world_size": float(self.execution.world_size),
                "rank": float(self.execution.rank),
                "model_dtype": str(next(self.components.model.parameters()).dtype),
                "scheduler_name": self.scheduler_name(),
            },
            "data": {
                "target_abs_mean": abs(mean_target),
                "input_abs_mean": float(inputs.detach().float().abs().mean().item()),
                "difficulty_scale": float(self._difficulty_scale),
                "hard_sample_weight": float(self._hard_sample_weight),
                "mean_sample_weight": float(sample_weights.detach().mean().item()),
                "work_units": work_units,
                "work_unit_name": "samples",
            },
            "diagnostics": {
                "batch_size": batch_size,
                "device": str(self.device),
                "mean_prediction": mean_prediction,
                "mean_target": mean_target,
                "frozen_parameter_names": self.frozen_parameter_names(),
                "active_adapters": dict(self._active_adapters),
                "difficulty_scale": float(self._difficulty_scale),
                "mean_sample_weight": float(sample_weights.detach().mean().item()),
                "step_latency_ms": step_latency_ms,
                "throughput_samples_per_sec": throughput,
                "amp_enabled": self._amp_enabled,
                "compile_enabled": self._compile_enabled,
                "amp_requested": self._amp_requested,
                "compile_requested": self._compile_requested,
                "distributed_requested": self.execution.distributed_requested(),
                "distributed_supported": self._distributed_supported,
                "world_size": self.execution.world_size,
                "rank": self.execution.rank,
                "model_dtype": str(next(self.components.model.parameters()).dtype),
                "scheduler_name": self.scheduler_name(),
                "scheduler_last_lr": self.scheduler_last_lr(),
                "distributed_metric_sync": metric_sync_active,
                "distributed_local_metrics": (
                    {"loss": loss_value, "gradient_norm": grad_norm}
                    if metric_sync_active
                    else {}
                ),
                **aux_details,
            },
        }

    def _work_units_for_step(self, local_batch_size: int) -> float:
        """Estimate global sample slots, assuming equal local batches by rank."""
        world_size = self.execution.world_size if self._distributed_active() else 1
        return float(local_batch_size * world_size)
