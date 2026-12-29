"""Governed write-back and native control replay for ForeignTrainerAdapter."""

from __future__ import annotations

from collections.abc import Mapping
from math import isclose, isfinite
from typing import Any

from ...core.bridge import BridgeStepResult
from ...governance import canonical_action
from ...governance.capabilities import DataWeightsBinding, NativeActionBinding, NativeControlBinding
from ...ops.learning_rate import set_group_learning_rates
from .._control_sync import ControlStepSync
from .types import _CONTROL_STATE_FIELDS, AppliedMutation, _ForeignAdapterContext


class _ForeignWritebackMixin(_ForeignAdapterContext):
    """Apply governed mutations back to native bindings, optimizers, args, and hooks."""

    def apply_safe_mutations(self, result: BridgeStepResult) -> list[AppliedMutation]:
        """Apply local safe writes; use report_step for collective agreement and checkpointing."""
        applied: list[AppliedMutation] = []
        allowed = {canonical_action(action) for action in self.safe_actions}
        mutations = result.mutations or ([result.last_mutation] if result.last_mutation is not None else [])
        target_lr: float | None = None
        action = "set_learning_rate"
        for mutation in mutations:
            action_key = canonical_action(mutation.action)
            if action_key not in allowed:
                continue
            if action_key == "adjust_learning_rate" and not self.apply_learning_rate:
                continue
            self.capabilities().require(action_key)
            if action_key != "adjust_learning_rate":
                applied.extend(self._apply_non_lr_mutation(action_key, mutation.value))
            else:
                action = mutation.action
                value = mutation.value
                if isinstance(value, Mapping):
                    value = value.get("learning_rate")
                if isinstance(value, (int, float)):
                    target_lr = float(value)

        if (
            self.apply_learning_rate
            and target_lr is None
            and "optimizer" in self.bridge.graph.nodes
            and self.capabilities().for_action("adjust_learning_rate").supported
        ):
            graph_lr = self.bridge.graph.get("optimizer").config.get("learning_rate")
            if isinstance(graph_lr, (int, float)):
                current = self.current_learning_rate()
                if current is None or abs(float(graph_lr) - current) > 1e-15:
                    target_lr = float(graph_lr)

        if target_lr is not None:
            applied.extend(self._write_learning_rate(action, target_lr))

        self.applied.extend(applied)
        return applied

    def restore_native_controls(self) -> list[AppliedMutation]:
        """Reapply governed controls after restoring a native checkpoint and sidecar.

        A framework checkpoint may predate a post-save Agent mutation. Call this
        after native targets are available and before the next framework update.
        Distributed callers must enter this method on every rank.
        """
        if not self._native_controls_restore_pending:
            return []
        is_dist = False
        try:
            is_dist, _rank, dist_mod = self._dist_info() if self.distributed_sync else (False, 0, None)
            sync = None
            if is_dist:
                assert dist_mod is not None
                sync = ControlStepSync(dist_mod, self._control_sequence, self.bridge.state.step)
            if sync is not None:
                sync.run(
                    "checkpoint-restore-native-controls-preflight",
                    self._writeback_contract,
                    require_equal=True,
                )
            applied = (
                sync.run("checkpoint-restore-native-controls", self._replay_native_controls, require_equal=True)
                if sync is not None
                else self._replay_native_controls()
            )
        except Exception as exc:
            self._control_failed = True
            self.bridge.state.status = "failed"
            self.bridge.state.diagnostics["mutation_recovery_required"] = True
            self.bridge.state.diagnostics["foreign_control_error"] = {
                "phase": "checkpoint-restore-native-controls",
                "sequence": self._control_sequence,
                "exception": repr(exc),
            }
            if is_dist:
                self.bridge.state.diagnostics["distributed_sync_error"] = repr(exc)
            raise RuntimeError(
                f"Foreign checkpoint-restore-native-controls failed; training must stop: {exc}"
            ) from exc
        self._native_controls_restore_pending = False
        self._control_sequence += 1
        self.applied.extend(applied)
        return applied

    def restore_native_learning_rate(self) -> list[AppliedMutation]:
        """Compatibility alias; restores all governed native controls from the sidecar."""
        return self.restore_native_controls()

    def _replay_native_controls(self) -> list[AppliedMutation]:
        tracker = self.bridge.intervention_tracker.counts
        native_action_bindings = {
            action: binding for action, binding in self.control_bindings.items()
            if isinstance(binding, NativeActionBinding)
        }
        replayable = {"adjust_learning_rate", *_CONTROL_STATE_FIELDS, *native_action_bindings}
        unknown = sorted(action for action, count in tracker.items() if count > 0 and action not in replayable)
        if unknown:
            raise ValueError(f"Restored sidecar has no native replay contract for interventions: {unknown}")

        applied: list[AppliedMutation] = []
        if tracker.get("adjust_learning_rate", 0) > 0:
            graph_lr = self.bridge.graph.get("optimizer").config.get("learning_rate")
            if not isinstance(graph_lr, (int, float)) or isinstance(graph_lr, bool):
                graph_lr = self.bridge.state.optimization.get("learning_rate", self.bridge.state.learning_rate)
            if not isinstance(graph_lr, (int, float)) or isinstance(graph_lr, bool):
                raise ValueError("Restored WeTrain sidecar has no governed learning rate")
            self.capabilities().require("adjust_learning_rate")
            applied.extend(self._write_learning_rate("adjust_learning_rate", float(graph_lr)))

        state_layers = {"optimization": self.bridge.state.optimization, "data": self.bridge.state.data}
        for action in sorted(_CONTROL_STATE_FIELDS):
            if tracker.get(action, 0) <= 0:
                continue
            layer_name, field_name = _CONTROL_STATE_FIELDS[action]
            value = state_layers[layer_name].get(field_name)
            if action == "adjust_data_weights":
                if not isinstance(value, Mapping):
                    raise ValueError("Restored WeTrain sidecar has no governed data weights")
            elif isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(float(value)):
                raise ValueError(f"Restored WeTrain sidecar has no finite governed value for {action}")
            self.capabilities().require(action)
            applied.extend(self._apply_non_lr_mutation(action, value))
        saved_controls = self.bridge.state.diagnostics.get("foreign_native_action_controls", {})
        for action in sorted(native_action_bindings):
            if tracker.get(action, 0) <= 0:
                continue
            binding = native_action_bindings[action]
            saved = saved_controls.get(action) if isinstance(saved_controls, Mapping) else None
            if not isinstance(saved, Mapping) or saved.get("binding_id") != binding.binding_id:
                raise ValueError(f"Restored sidecar has no matching native binding identity for {action}")
            value = saved.get("value")
            if not isinstance(value, Mapping):
                raise ValueError(f"Restored sidecar has no governed object value for {action}")
            self.capabilities().require(action)
            applied.extend(self._apply_non_lr_mutation(action, value))
        return applied

    def _write_learning_rate(self, action: str, target_lr: float) -> list[AppliedMutation]:
        self.capabilities().require("adjust_learning_rate")
        if not isfinite(target_lr) or target_lr < 0:
            raise ValueError("Native learning rate must be finite and non-negative")
        applied: list[AppliedMutation] = []
        if self.learning_rate_binding is not None:
            self.learning_rate_binding.write(target_lr)
            applied.append(AppliedMutation(action=action, value=target_lr, target=self.learning_rate_binding.target))
        if self.optimizer is not None:
            groups = self._optimizer_param_groups()
            if groups is None:
                raise ValueError(
                    "bound optimizer(s) must expose non-empty param_groups of mutable mappings for LR write-back"
                )
            set_group_learning_rates(groups, target_lr)
            target = "optimizer" if len(self._optimizer_entries()) == 1 else "optimizers"
            applied.append(AppliedMutation(action=action, value=target_lr, target=target))

        self.bridge.graph.mutate_node("optimizer", learning_rate=target_lr)
        self.bridge.state.learning_rate = target_lr
        self.bridge.state.optimization["learning_rate"] = target_lr
        hook = self._hook_for(action)
        if callable(hook):
            hook(target_lr)
            applied.append(AppliedMutation(action=action, value=target_lr, target="hook"))
        if self.learning_rate_binding is not None or self.optimizer is not None:
            actual_lr = self.current_learning_rate()
            if actual_lr is None or not isclose(actual_lr, target_lr, rel_tol=1e-6, abs_tol=0.0):
                raise ValueError("Native learning-rate readback does not match the requested value")
        return applied

    def _apply_non_lr_mutation(self, action: str, value: Any) -> list[AppliedMutation]:
        action_key = canonical_action(action)
        binding = self.control_bindings.get(action_key)
        if binding is not None:
            if isinstance(binding, NativeActionBinding):
                if not isinstance(value, Mapping):
                    raise ValueError(f"{action_key} requires an object payload")
                actual = binding.apply(value)
                controls = self.bridge.state.diagnostics.get("foreign_native_action_controls", {})
                controls = dict(controls) if isinstance(controls, Mapping) else {}
                controls[action_key] = {"binding_id": binding.binding_id, "value": actual}
                self.bridge.state.diagnostics["foreign_native_action_controls"] = controls
                return [AppliedMutation(action=action_key, value=actual, target=binding.target)]
            if isinstance(binding, DataWeightsBinding):
                if not isinstance(value, Mapping):
                    raise ValueError("adjust_data_weights requires a named weight mapping")
                nested_weights = value.get("data_weights")
                control_value = nested_weights if isinstance(nested_weights, Mapping) else value
                actual_weights = binding.apply(control_value)
                return [AppliedMutation(action=action_key, value=actual_weights, target=binding.target)]
            if not isinstance(binding, NativeControlBinding):
                raise TypeError(f"Unsupported control binding type for {action_key}")
            native_scalar: Any = value
            if isinstance(value, Mapping):
                field_name = _CONTROL_STATE_FIELDS[action_key][1]
                native_scalar = value.get("gamma" if action_key == "adjust_scheduler_gamma" else field_name)
            actual_scalar = binding.apply(native_scalar)
            return [AppliedMutation(action=action_key, value=actual_scalar, target=binding.target)]

        records: list[AppliedMutation] = []
        target = "state"
        if action == "adjust_max_grad_norm" and isinstance(value, (int, float)):
            norm_val = float(value)
            self.bridge.state.optimization["max_grad_norm"] = norm_val
            if self.trainer_args is not None and hasattr(self.trainer_args, "max_grad_norm"):
                self.trainer_args.max_grad_norm = norm_val
                target = "trainer_args"
            records.append(AppliedMutation(action=action, value=norm_val, target=target))
        elif action == "adjust_kl_coefficient" and isinstance(value, (int, float)):
            kl_val = float(value)
            self.bridge.state.optimization["kl_coefficient"] = kl_val
            if self.trainer_args is not None:
                for attr in ("kl_coef", "beta", "kl_coefficient"):
                    if hasattr(self.trainer_args, attr):
                        setattr(self.trainer_args, attr, kl_val)
                        target = f"trainer_args.{attr}"
                        break
            records.append(AppliedMutation(action=action, value=kl_val, target=target))
        elif action == "adjust_entropy_coefficient" and isinstance(value, (int, float)):
            ent_val = float(value)
            self.bridge.state.optimization["entropy_coefficient"] = ent_val
            if self.trainer_args is not None:
                for attr in ("entropy_coeff", "entropy_coefficient", "ent_coef"):
                    if hasattr(self.trainer_args, attr):
                        setattr(self.trainer_args, attr, ent_val)
                        target = f"trainer_args.{attr}"
                        break
            records.append(AppliedMutation(action=action, value=ent_val, target=target))
        elif action in {"adjust_data_weights", "set_data_curriculum", "set_hard_sample_weight"}:
            records.append(AppliedMutation(action=action, value=value, target="data"))

        hook = self._hook_for(action)
        if callable(hook):
            hook(value)
            if records and records[-1].target in {"state", "data"}:
                records[-1] = AppliedMutation(action=action, value=value, target="hook")
            elif not records:
                records.append(AppliedMutation(action=action, value=value, target="hook"))
        return records
