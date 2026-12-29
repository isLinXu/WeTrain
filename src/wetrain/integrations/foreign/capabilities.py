"""Capabilities, bindings, hooks, and current-value readers for ForeignTrainerAdapter."""

from __future__ import annotations

from collections.abc import Callable, Mapping, MutableMapping, Sequence
from typing import Any

from ...governance import canonical_action
from ...governance.action_contract import FOREIGN_TRAINER_ARGS, FOREIGN_WRITEBACK_ACTIONS
from ...governance.capabilities import (
    ActionCapability,
    BackendCapabilities,
    DataWeightsBinding,
    NativeActionBinding,
    NativeControlBinding,
)
from ...ops.learning_rate import normalize_learning_rate
from ..collectives import ForeignCollective, TorchDistributedCollective, validate_foreign_collective
from .types import _ForeignAdapterContext, _WritebackHookChain


class _ForeignCapabilitiesMixin(_ForeignAdapterContext):
    """Capability declarations, control bindings, write-back hooks, and native reads."""

    def _rollback_tracks_action(self, action: str) -> bool:
        policy = self.bridge.rollback_policy
        return bool(
            policy is not None
            and policy.enabled
            and policy.window_steps > 0
            and canonical_action(action) in {canonical_action(item) for item in policy.actions}
        )

    def _native_action_governance_issue(self, action: str) -> str | None:
        policy = self.bridge.intervention_policy
        if policy is None:
            return "Native actions require an explicit InterventionPolicy rule with max_calls"
        policy.validate()
        rule = policy.rules.get(action)
        if rule is None or rule.max_calls is None or rule.max_calls <= 0:
            return "Native actions require an explicit positive InterventionRule.max_calls budget"
        if self._rollback_tracks_action(action):
            return "RollbackPolicy cannot watch a NativeActionBinding without compensation"
        return None

    def _normalize_native_action(
        self, action: str, payload: Mapping[str, Any]
    ) -> dict[str, Any] | None:
        binding = self.control_bindings.get(canonical_action(action))
        if not isinstance(binding, NativeActionBinding):
            return None
        issue = self._native_action_governance_issue(binding.action)
        if issue is not None:
            raise ValueError(issue)
        return binding.normalize_value(payload)

    def _hook_for(self, action: str) -> Callable[[Any], None] | None:
        action = canonical_action(action)
        for name, callback in self.writeback_hooks.items():
            if canonical_action(name) == action:
                return callback
        return None

    def _optimizer_entries(self) -> tuple[Any, ...]:
        """Return one or more native optimizers bound to the shared LR control."""
        if self.optimizer is None:
            return ()
        if getattr(self.optimizer, "param_groups", None) is not None:
            return (self.optimizer,)
        if isinstance(self.optimizer, Sequence) and not isinstance(self.optimizer, (str, bytes, bytearray)):
            return tuple(self.optimizer)
        return (self.optimizer,)

    def _optimizer_param_groups(self) -> list[MutableMapping[str, Any]] | None:
        """Flatten optimizer groups; a partial or malformed binding is unsupported."""
        entries = self._optimizer_entries()
        if not entries:
            return None
        groups: list[MutableMapping[str, Any]] = []
        for optimizer in entries:
            param_groups = getattr(optimizer, "param_groups", None)
            if not isinstance(param_groups, list) or not param_groups:
                return None
            if any(not isinstance(group, MutableMapping) for group in param_groups):
                return None
            groups.extend(param_groups)
        return groups or None

    def capabilities(self) -> BackendCapabilities:
        """Describe actual bound write targets, separately from intervention policy."""
        allowed = {canonical_action(action) for action in self.safe_actions}
        actions = [
            ActionCapability("stop_training", True, "should_stop", verification="cooperative"),
            ActionCapability("record_report", True, "control_plane"),
            ActionCapability("persist_memory", True, "control_plane"),
        ]
        attributes = FOREIGN_TRAINER_ARGS
        candidates = allowed | set(attributes) | {"adjust_learning_rate", "switch_optimizer", "restore_checkpoint"}
        candidates |= set(self.control_bindings)
        native_actions = set(FOREIGN_WRITEBACK_ACTIONS)
        native_actions |= {
            action for action, binding in self.control_bindings.items()
            if isinstance(binding, NativeActionBinding)
        }
        for action in sorted(candidates - {item.action for item in actions}):
            target, verification = "none", "declared"
            binding = self.control_bindings.get(action)
            if binding is not None:
                target, verification = binding.target, "readback"
            elif self._hook_for(action) is not None:
                target = f"hook.{action}"
            if action == "adjust_learning_rate":
                groups = self._optimizer_param_groups()
                if self.learning_rate_binding is not None:
                    target, verification = self.learning_rate_binding.target, "readback"
                elif groups is not None:
                    target = (
                        "optimizer.param_groups"
                        if len(self._optimizer_entries()) == 1
                        else "optimizers.param_groups"
                    )
                    verification = "readback"
                    if self._hook_for(action) is not None:
                        target += "+writeback_hook"
            elif self.trainer_args is not None:
                for attribute in attributes.get(action, ()):
                    if hasattr(self.trainer_args, attribute):
                        target = f"trainer_args.{attribute}"
                        break
            writes_enabled = not self._finishing and not self._control_failed
            action_enabled = writes_enabled and (action != "adjust_learning_rate" or self.apply_learning_rate)
            supported = action_enabled and action in allowed and target != "none"
            if supported:
                reason = ""
            elif not writes_enabled:
                reason = "Native writes are disabled"
            elif action == "adjust_learning_rate" and not self.apply_learning_rate:
                reason = "Learning-rate writes are disabled"
            elif action not in allowed:
                reason = "Action is not allowed for write-back"
            else:
                reason = "No native write target is bound"
            # Framework checkpoints cannot be restored by a control-plane sidecar.
            if action == "restore_checkpoint":
                supported, reason = False, "Framework owns checkpoint recovery"
            elif action not in native_actions:
                supported, reason = False, "No foreign mutation execution contract for this action"
            elif isinstance(binding, NativeActionBinding):
                issue = self._native_action_governance_issue(action)
                if issue is not None:
                    supported, reason = False, issue
            if not supported or action not in native_actions:
                write_point = "unspecified"
            elif action == "adjust_data_weights":
                write_point = "first_native_sampler_draw_after_write_prefetch_dependent"
            elif isinstance(binding, NativeActionBinding):
                write_point = binding.write_point
            elif target.startswith("trainer_args."):
                write_point = "framework_dependent_trainer_args_consumption_after_report_step"
            else:
                write_point = "during_report_step_before_return_and_next_framework_update"
            actions.append(ActionCapability(action, supported, target, reason, verification, write_point))
        return BackendCapabilities(
            self.capability_name,
            tuple(actions),
            loop_owner="framework",
            checkpoint_owner="framework",
            observed_fields=(
                "metrics.*",
                "optimization.*",
                "representation.*",
                "runtime.*",
                "data.*",
                "diagnostics.*",
            ),
            stop_contract=(
                "Cooperative: the adapter returns should_stop; the framework callback or caller "
                "must propagate it to the native loop"
            ),
            recovery_contract=(
                "Restore the authoritative native framework checkpoint and matching WeTrain sidecar "
                "on every rank, bind native control targets, and call restore_native_controls() "
                "on every rank before the next update"
            ),
        )

    def register_writeback_hook(self, action: str, callback: Callable[[Any], None]) -> None:
        """Register a custom callback invoked when ``action`` is safely mutated."""
        action = canonical_action(action)
        if action in self.control_bindings:
            raise ValueError(f"Use either a NativeControlBinding or a write-back hook for {action}, not both")
        if not callable(callback):
            raise TypeError("writeback hook must be callable")
        self.writeback_hooks = {
            name: hook for name, hook in self.writeback_hooks.items() if canonical_action(name) != action
        }
        self.writeback_hooks[action] = callback
        if action not in self.safe_actions:
            self.safe_actions = (*self.safe_actions, action)

    def add_writeback_hook(self, action: str, callback: Callable[[Any], None]) -> None:
        """Add a write-back callback without replacing an existing framework hook."""
        if not callable(callback):
            raise TypeError("writeback hook must be callable")
        action = canonical_action(action)
        existing = self._hook_for(action)
        if existing is None:
            self.register_writeback_hook(action, callback)
            return
        if isinstance(existing, _WritebackHookChain):
            existing.callbacks.append(callback)
        else:
            self.register_writeback_hook(action, _WritebackHookChain([existing, callback]))

    def register_control_binding(
        self, binding: NativeControlBinding | DataWeightsBinding | NativeActionBinding
    ) -> None:
        """Bind and verify one native control owned by the external training loop."""
        if not isinstance(binding, (NativeControlBinding, DataWeightsBinding, NativeActionBinding)):
            raise TypeError("binding must be a supported native control binding")
        action = binding.action
        if action in self.control_bindings:
            raise ValueError(f"A native control binding is already registered for {action}")
        if self._hook_for(action) is not None:
            raise ValueError(f"Use either a NativeControlBinding or a write-back hook for {action}, not both")
        if isinstance(binding, NativeActionBinding) and self._rollback_tracks_action(action):
            raise ValueError(f"RollbackPolicy cannot watch {action}: NativeActionBinding has no compensation contract")
        self.control_bindings[action] = binding
        if action not in {canonical_action(item) for item in self.safe_actions}:
            self.safe_actions = (*self.safe_actions, action)

    def current_learning_rate(self) -> float | None:
        """Return the LR WeTrain currently believes should be active."""
        if self.learning_rate_binding is not None:
            if self.optimizer is not None:
                raise ValueError("Choose optimizer or learning_rate_binding, not both")
            return self.learning_rate_binding.current()
        if self.optimizer is not None:
            groups = self._optimizer_param_groups()
            if groups is None:
                raise ValueError(
                    "bound optimizer(s) must expose non-empty param_groups of mutable mappings for LR write-back"
                )
            return normalize_learning_rate(groups[0].get("lr"))
        optimizer_node = self.bridge.graph.nodes.get("optimizer")
        graph_lr = optimizer_node.config.get("learning_rate") if optimizer_node is not None else None
        if isinstance(graph_lr, (int, float)):
            return float(graph_lr)
        state_lr = self.bridge.state.learning_rate
        return float(state_lr) if isinstance(state_lr, (int, float)) else None

    def current_max_grad_norm(self) -> float | None:
        val = self.bridge.state.optimization.get("max_grad_norm")
        if isinstance(val, (int, float)):
            return float(val)
        if self.trainer_args is not None:
            raw = getattr(self.trainer_args, "max_grad_norm", None)
            if isinstance(raw, (int, float)):
                return float(raw)
        return None

    def _read_bound_control_values(self) -> dict[str, Any]:
        return {action: binding.current() for action, binding in self.control_bindings.items()}

    def current_kl_coefficient(self) -> float | None:
        val = self.bridge.state.optimization.get("kl_coefficient")
        return float(val) if isinstance(val, (int, float)) else None

    def current_entropy_coefficient(self) -> float | None:
        val = self.bridge.state.optimization.get("entropy_coefficient")
        return float(val) if isinstance(val, (int, float)) else None

    def current_data_weights(self) -> dict[str, float] | None:
        val = self.bridge.state.data.get("data_weights")
        return dict(val) if isinstance(val, dict) else None

    def _dist_info(self) -> tuple[bool, int, ForeignCollective | None]:
        """Return the configured foreign collective or initialized Torch group."""
        if self.distributed_collective is not None:
            rank, world_size = validate_foreign_collective(self.distributed_collective)
            return world_size > 1, rank, self.distributed_collective
        try:
            import torch.distributed as dist

        except ImportError:
            return False, 0, None
        if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
            collective = TorchDistributedCollective(dist)
            return True, collective.rank, collective
        return False, 0, None

    def _writeback_contract(self) -> dict[str, Any]:
        return {
            "learning_rate_enabled": self.apply_learning_rate,
            "safe_actions": sorted(set(self.safe_actions)),
            "hooks": sorted(self.writeback_hooks),
            "native_action_bindings": [
                {
                    "action": action,
                    "binding_id": binding.binding_id,
                    "target": binding.target,
                    "write_point": binding.write_point,
                }
                for action, binding in sorted(self.control_bindings.items())
                if isinstance(binding, NativeActionBinding)
            ],
            "capabilities": self.capabilities().to_dict(),
        }
