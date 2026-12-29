from __future__ import annotations

from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import dataclass
from math import isfinite
from typing import Any, cast

from ..core.graph import Graph
from ..core.state import TrainingState
from ..ops.adapters import AdapterSpec
from ..ops.learning_rate import (
    capture_group_learning_rates,
    normalize_learning_rate,
    restore_group_learning_rates,
    set_group_learning_rates,
)
from .action_contract import RECOVERY_EXEMPT_ACTIONS
from .capabilities import BackendCapabilities
from .control_validation import normalize_data_weights, normalize_native_control_value
from .policy import canonical_action


@dataclass(slots=True)
class MutationResult:
    """Metadata about the latest runtime mutation."""

    action: str
    affected_fields: list[str]
    value: Any = None
    snapshot_before: dict[str, Any] | None = None


class MutationHandler:
    """Single entry point for backend, graph, and state mutation sync."""

    def __init__(self, graph: Graph, state: TrainingState, backend: Any | None = None) -> None:
        self.graph = graph
        self.state = state
        self.backend = backend
        self.last_result: MutationResult | None = None
        self.results: list[MutationResult] = []
        self.review_mutation: Callable[[str, dict[str, Any]], None] | None = None
        self.capability_provider: Callable[[], BackendCapabilities] | None = None
        self.native_action_normalizer: (
            Callable[[str, Mapping[str, Any]], dict[str, Any] | None] | None
        ) = None
        self.recovery_check: Callable[[], None] | None = None
        self._recovery_required = False
        self._recovery_error: str | None = None

    @property
    def recovery_required(self) -> bool:
        return self._recovery_required

    def latch_recovery_required(self, error: BaseException) -> None:
        """Remember uncertain native/control effects outside mutable state."""
        if self._recovery_required:
            return
        self._recovery_required = True
        self._recovery_error = repr(error)

    def clear_recovery_required(self) -> None:
        """Clear only after a successful, authoritative restore."""
        self._recovery_required = False
        self._recovery_error = None

    def require_recovered(self) -> None:
        """Reject training writes while native or control recovery is required."""
        if self.recovery_check is not None:
            self.recovery_check()
        if self._recovery_required:
            raise RuntimeError(
                f"Backend recovery is required before further mutations: {self._recovery_error}"
            )
        if self.state.diagnostics.get("mutation_recovery_required"):
            raise RuntimeError("Backend recovery is required before further mutations")

    def require_action_ready(self, action: str) -> None:
        if canonical_action(action) not in RECOVERY_EXEMPT_ACTIONS:
            self.require_recovered()

    def capabilities(self) -> BackendCapabilities | None:
        provider = self.capability_provider or getattr(self.backend, "control_capabilities", None)
        if provider is None:
            return None  # Legacy/custom runtimes without a declared contract.
        result = provider()
        if not isinstance(result, BackendCapabilities):
            raise TypeError("control_capabilities must return BackendCapabilities")
        return result

    def bind(self, graph: Graph, state: TrainingState, backend: Any | None = None) -> None:
        self.graph = graph
        self.state = state
        self.backend = backend

    def learning_rate(self) -> float | None:
        if "optimizer" not in self.graph.nodes:
            return self.state.learning_rate
        return self.graph.get("optimizer").config.get("learning_rate")

    def _learning_rate_floor(self) -> float:
        """Return the runtime-wide LR floor recorded on the optimizer node."""
        if "optimizer" not in self.graph.nodes:
            return 0.0
        raw_floor = self.graph.get("optimizer").config.get("min_lr", 0.0)
        try:
            floor = float(raw_floor)
        except (TypeError, ValueError) as exc:
            raise ValueError("optimizer.min_lr must be a finite number") from exc
        if not isfinite(floor):
            raise ValueError("optimizer.min_lr must be a finite number")
        return max(0.0, floor)

    def _clamp_learning_rate(self, value: float) -> float:
        try:
            requested = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError("learning_rate must be a finite number") from exc
        if not isfinite(requested):
            raise ValueError("learning_rate must be a finite number")
        return max(self._learning_rate_floor(), requested)

    def set_learning_rate(self, value: float) -> None:
        # P0 fix: enforce a hard LR floor so no agent — individually or through
        # coordination merge — can drive the learning rate below a sane minimum.
        # The floor is taken from the optimizer graph node's ``min_lr`` config
        # (set by TorchExperiment.torch() from the optimizer's initial LR).
        min_lr = self._learning_rate_floor()
        clamped = self._clamp_learning_rate(value)
        requested = float(value)
        self._authorize("adjust_learning_rate", {"learning_rate": clamped})
        if self.backend is not None and hasattr(self.backend, "components"):
            set_group_learning_rates(self.backend.components.optimizer.param_groups, clamped)
        if "optimizer" in self.graph.nodes:
            self.graph.mutate_node("optimizer", learning_rate=clamped)
        else:
            from ..core.graph import GraphNode

            self.graph.add_node(GraphNode(name="optimizer", kind="optimizer", config={"learning_rate": clamped}))
        self.state.learning_rate = clamped
        self.state.optimization["learning_rate"] = float(clamped)
        if clamped != requested:
            self.state.diagnostics["lr_clamped"] = {
                "requested": requested,
                "applied": clamped,
                "min_lr": min_lr,
            }
        self._record(
            "set_learning_rate",
            ["optimizer.learning_rate", "state.learning_rate", "state.optimization"],
            value=clamped,
        )

    def switch_optimizer(
        self,
        optimizer_name: str,
        *,
        learning_rate: float | None = None,
        **optimizer_kwargs: Any,
    ) -> str:
        self._authorize("switch_optimizer", {"optimizer_name": optimizer_name})
        requested_lr = learning_rate
        if requested_lr is None:
            current_lr = self.learning_rate()
            if current_lr is not None:
                requested_lr = current_lr
        if requested_lr is not None:
            requested_lr = self._clamp_learning_rate(requested_lr)
            self._authorize("adjust_learning_rate", {"learning_rate": requested_lr})

        if self.backend is not None and hasattr(self.backend, "switch_optimizer"):
            applied_name = cast(str, self.backend.switch_optimizer(
                optimizer_name,
                learning_rate=requested_lr,
                **optimizer_kwargs,
            ))
            applied_lr = self.backend.components.optimizer.param_groups[0]["lr"]
        else:
            applied_name = optimizer_name.lower()
            applied_lr = requested_lr if requested_lr is not None else self.learning_rate()

        if applied_lr is not None:
            applied_lr = self._clamp_learning_rate(applied_lr)
            if self.backend is not None and hasattr(self.backend, "components"):
                for param_group in self.backend.components.optimizer.param_groups:
                    param_group["lr"] = applied_lr

        self.graph.mutate_node(
            "optimizer",
            name=applied_name,
            learning_rate=applied_lr,
            optimizer_kwargs=dict(optimizer_kwargs),
        )
        self.state.learning_rate = applied_lr
        if applied_lr is not None:
            self.state.optimization["learning_rate"] = float(applied_lr)
        self.state.runtime["optimizer_name"] = applied_name
        self.state.diagnostics["optimizer_name"] = applied_name
        self._record(
            "switch_optimizer",
            ["optimizer", "state.learning_rate", "state.optimization", "state.runtime", "state.diagnostics"],
            value=applied_name,
        )
        return applied_name

    def set_scheduler_gamma(self, gamma: float) -> float:
        gamma = normalize_native_control_value("adjust_scheduler_gamma", gamma)
        self._authorize("adjust_scheduler_gamma", {"gamma": gamma})
        setter = getattr(self.backend, "set_scheduler_gamma", None)
        if callable(setter):
            applied = normalize_native_control_value("adjust_scheduler_gamma", setter(gamma))
        elif self.capabilities() is not None:
            applied = float(gamma)
        else:
            raise ValueError("Active runtime backend does not support scheduler mutation.")
        self.graph.mutate_node("optimizer", scheduler_gamma=applied)
        self.state.optimization["scheduler_gamma"] = float(applied)
        self.state.diagnostics["scheduler_gamma"] = applied
        self._record(
            "set_scheduler_gamma",
            ["optimizer.scheduler_gamma", "state.optimization", "state.diagnostics"],
            value=applied,
        )
        return applied

    def freeze_modules(self, module_names: list[str]) -> list[str]:
        self._authorize("freeze_modules", {"module_names": module_names})
        backend = self._require_backend("freeze_modules", "Active runtime backend does not support module freezing.")
        frozen = cast(list[str], backend.freeze_modules(module_names))
        if frozen:
            self._sync_model_and_optimizer_state()
            self.state.diagnostics["frozen_parameter_names"] = backend.frozen_parameter_names()
        self._record(
            "freeze_modules",
            ["torch_model", "optimizer", "state.metrics", "state.diagnostics"],
            value=frozen,
        )
        return frozen

    def unfreeze_modules(self, module_names: list[str]) -> list[str]:
        self._authorize("unfreeze_modules", {"module_names": module_names})
        backend = self._require_backend("unfreeze_modules", "Active runtime backend does not support module unfreezing.")
        unfrozen = cast(list[str], backend.unfreeze_modules(module_names))
        if unfrozen:
            self._sync_model_and_optimizer_state()
            self.state.diagnostics["frozen_parameter_names"] = backend.frozen_parameter_names()
        self._record(
            "unfreeze_modules",
            ["torch_model", "optimizer", "state.metrics", "state.diagnostics"],
            value=unfrozen,
        )
        return unfrozen

    def inject_adapters(self, module_names: list[str], rank: int = 2, alpha: float = 1.0) -> list[str]:
        self._authorize("inject_lora", {"module_names": module_names, "rank": rank, "alpha": alpha})
        backend = self._require_backend("inject_lora", "Active runtime backend does not support adapter injection.")
        injected = cast(list[str], backend.inject_lora(AdapterSpec(module_names=module_names, rank=rank, alpha=alpha)))
        if injected:
            self._sync_model_and_optimizer_state(include_adapters=True)
            self.state.diagnostics["active_adapters"] = backend.active_adapters()
        self._record(
            "inject_adapters",
            ["torch_model", "optimizer", "state.metrics", "state.runtime", "state.diagnostics"],
            value=injected,
        )
        return injected

    def remove_adapters(self, module_names: list[str]) -> list[str]:
        self._authorize("remove_lora", {"module_names": module_names})
        backend = self._require_backend("remove_lora", "Active runtime backend does not support adapter removal.")
        removed = cast(list[str], backend.remove_lora(module_names))
        if removed:
            self._sync_model_and_optimizer_state(include_adapters=True)
            self.state.diagnostics["active_adapters"] = backend.active_adapters()
        self._record(
            "remove_adapters",
            ["torch_model", "optimizer", "state.metrics", "state.runtime", "state.diagnostics"],
            value=removed,
        )
        return removed

    def set_data_curriculum(self, *, difficulty_scale: float) -> float:
        difficulty_scale = normalize_native_control_value("set_data_curriculum", difficulty_scale)
        self._authorize("set_data_curriculum", {"difficulty_scale": difficulty_scale})
        if self.backend is not None and hasattr(self.backend, "set_difficulty_scale"):
            applied = normalize_native_control_value(
                "set_data_curriculum", self.backend.set_difficulty_scale(difficulty_scale)
            )
        else:
            applied = float(difficulty_scale)
        if "torch_dataset" in self.graph.nodes:
            self.graph.mutate_node("torch_dataset", difficulty_scale=applied)
        self.state.data["difficulty_scale"] = applied
        self.state.diagnostics["difficulty_scale"] = applied
        self._record(
            "set_data_curriculum",
            ["torch_dataset", "state.data", "state.diagnostics"],
            value=applied,
        )
        return applied

    def set_hard_sample_weight(self, weight: float) -> float:
        weight = normalize_native_control_value("set_hard_sample_weight", weight)
        self._authorize("set_hard_sample_weight", {"hard_sample_weight": weight})
        if self.backend is not None and hasattr(self.backend, "set_hard_sample_weight"):
            applied = normalize_native_control_value(
                "set_hard_sample_weight", self.backend.set_hard_sample_weight(weight)
            )
        else:
            applied = float(weight)
        if "torch_dataset" in self.graph.nodes:
            self.graph.mutate_node("torch_dataset", hard_sample_weight=applied)
        self.state.data["hard_sample_weight"] = applied
        self.state.diagnostics["hard_sample_weight"] = applied
        self._record(
            "set_hard_sample_weight",
            ["torch_dataset", "state.data", "state.diagnostics"],
            value=applied,
        )
        return applied

    def set_max_grad_norm(self, value: float) -> float:
        if isinstance(value, bool) or not isfinite(float(value)):
            raise ValueError("max_grad_norm must be a finite number")
        applied = max(0.0, float(value))
        self._authorize("adjust_max_grad_norm", {"max_grad_norm": applied})
        if self.backend is not None and hasattr(self.backend, "set_max_grad_norm"):
            applied = float(self.backend.set_max_grad_norm(applied))
        if "optimizer" in self.graph.nodes:
            self.graph.mutate_node("optimizer", max_grad_norm=applied)
        self.state.optimization["max_grad_norm"] = applied
        self.state.diagnostics["max_grad_norm"] = applied
        self._record(
            "adjust_max_grad_norm",
            ["optimizer.max_grad_norm", "state.optimization", "state.diagnostics"],
            value=applied,
        )
        return applied

    def set_kl_coefficient(self, value: float) -> float:
        if isinstance(value, bool) or not isfinite(float(value)):
            raise ValueError("kl_coefficient must be a finite number")
        applied = max(0.0, float(value))
        self._authorize("adjust_kl_coefficient", {"kl_coefficient": applied})
        if "optimizer" in self.graph.nodes:
            self.graph.mutate_node("optimizer", kl_coefficient=applied)
        self.state.optimization["kl_coefficient"] = applied
        self.state.diagnostics["kl_coefficient"] = applied
        self._record(
            "adjust_kl_coefficient",
            ["optimizer.kl_coefficient", "state.optimization", "state.diagnostics"],
            value=applied,
        )
        return applied

    def set_entropy_coefficient(self, value: float) -> float:
        if isinstance(value, bool) or not isfinite(float(value)):
            raise ValueError("entropy_coefficient must be a finite number")
        applied = max(0.0, float(value))
        self._authorize("adjust_entropy_coefficient", {"entropy_coefficient": applied})
        if "optimizer" in self.graph.nodes:
            self.graph.mutate_node("optimizer", entropy_coefficient=applied)
        self.state.optimization["entropy_coefficient"] = applied
        self.state.diagnostics["entropy_coefficient"] = applied
        self._record(
            "adjust_entropy_coefficient",
            ["optimizer.entropy_coefficient", "state.optimization", "state.diagnostics"],
            value=applied,
        )
        return applied

    def set_data_weights(self, weights: dict[str, float]) -> dict[str, float]:
        normalized = normalize_data_weights(weights)
        self._authorize("adjust_data_weights", {"data_weights": normalized})
        if "torch_dataset" in self.graph.nodes:
            self.graph.mutate_node("torch_dataset", data_weights=dict(normalized))
        self.state.data["data_weights"] = dict(normalized)
        self.state.diagnostics["data_weights"] = dict(normalized)
        self._record(
            "adjust_data_weights",
            ["torch_dataset.data_weights", "state.data", "state.diagnostics"],
            value=dict(normalized),
        )
        return normalized

    def apply_native_action(self, action: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Queue one explicitly bound foreign action after normalization and governance."""
        action = canonical_action(action)
        normalized = self.normalize_native_action_payload(action, payload)
        if normalized is None:
            raise ValueError(f"No native action binding is registered for {action}")
        self._authorize(action, normalized)
        self._record(action, [f"foreign_native_action.{action}"], value=normalized)
        return deepcopy(normalized)

    def normalize_native_action_payload(
        self, action: str, payload: Mapping[str, Any]
    ) -> dict[str, Any] | None:
        """Normalize a bound action before decision review, or return None for built-ins."""
        action = canonical_action(action)
        if self.native_action_normalizer is None:
            return None
        normalized = self.native_action_normalizer(action, payload)
        if normalized is None:
            return None
        if not isinstance(normalized, dict):
            raise TypeError("native action normalizer must return an object")
        return deepcopy(normalized)

    def _sync_model_and_optimizer_state(self, *, include_adapters: bool = False) -> None:
        backend = self._require_backend("components", "Active runtime backend is unavailable.")
        model_config: dict[str, Any] = {
            "frozen_modules": backend.frozen_parameter_names(),
        }
        if include_adapters:
            model_config["active_adapters"] = backend.active_adapters()
        self.graph.mutate_node("torch_model", **model_config)

        optimizer_config: dict[str, Any] = {
            "learning_rate": normalize_learning_rate(backend.components.optimizer.param_groups[0]["lr"]),
            "trainable_parameter_count": backend.trainable_parameter_count(),
        }
        if include_adapters:
            optimizer_config["adapter_parameter_count"] = backend.adapter_parameter_count()
        self.graph.mutate_node("optimizer", **optimizer_config)

        self.state.learning_rate = float(optimizer_config["learning_rate"])
        self.state.metrics["trainable_parameter_count"] = float(backend.trainable_parameter_count())
        if include_adapters:
            self.state.metrics["adapter_parameter_count"] = float(backend.adapter_parameter_count())
            self.state.runtime["active_adapter_count"] = float(len(backend.active_adapters()))

    def _require_backend(self, capability: str, message: str) -> Any:
        if self.backend is None or not hasattr(self.backend, capability):
            raise ValueError(message)
        return self.backend

    def _record(self, action: str, affected_fields: list[str], *, value: Any = None) -> None:
        self.last_result = MutationResult(action=action, affected_fields=affected_fields, value=value)
        self.results.append(self.last_result)

    def _authorize(self, action: str, payload: dict[str, Any]) -> None:
        self.require_action_ready(action)
        capabilities = self.capabilities()
        if capabilities is not None:
            capabilities.require(action)
        if self.review_mutation is not None:
            self.review_mutation(action, payload)

    def control_snapshot(self) -> dict[str, Any]:
        """Capture compensatable control state, never model weights."""
        graph = self.graph.clone()
        groups = None
        if self.backend is not None and hasattr(self.backend, "components"):
            groups = capture_group_learning_rates(self.backend.components.optimizer.param_groups)
        snapshot_provider = getattr(self.backend, "control_state_snapshot", None)
        backend_control_state = snapshot_provider() if callable(snapshot_provider) else None
        return {
            "nodes": graph.nodes, "edges": graph.edges,
            "state": deepcopy(self.state.__dict__), "groups": groups,
            "backend_control_state_supported": callable(snapshot_provider),
            "backend_control_state": deepcopy(backend_control_state),
            "last_result": self.last_result, "results": list(self.results),
        }

    def restore_control(self, snapshot: dict[str, Any]) -> None:
        # Control snapshots cannot repair a partially restored native backend.
        self.require_recovered()
        # Restore backend values before committing the Python state. An error
        # here must fail closed; callers cannot claim a successful rollback.
        restore_group_learning_rates(snapshot["groups"] or [])
        if snapshot.get("backend_control_state_supported"):
            restore_provider = getattr(self.backend, "restore_control_state", None)
            if not callable(restore_provider):
                raise ValueError("Backend cannot restore its captured control state")
            restore_provider(deepcopy(snapshot["backend_control_state"]))
        self.graph.nodes = snapshot["nodes"]
        self.graph.edges = snapshot["edges"]
        self.graph._outgoing.clear()
        self.graph._incoming.clear()
        self.graph.__post_init__()
        timeline_id = self.state.timeline_id
        self.state.__dict__.clear()
        self.state.__dict__.update(snapshot["state"])
        self.state.timeline_id = timeline_id
        self.state.coerce_layers()
        self.last_result = snapshot["last_result"]
        self.results[:] = snapshot["results"]
