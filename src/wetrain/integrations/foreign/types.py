"""Shared types and mixin attribute contract for ForeignTrainerAdapter."""

from __future__ import annotations

from collections.abc import Callable, Mapping, MutableMapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from ...core.bridge import BridgeStepResult, GenericTrainingBridge
from ...governance.action_contract import FOREIGN_CONTROL_STATE_FIELDS
from ...governance.capabilities import (
    BackendCapabilities,
    DataWeightsBinding,
    LearningRateBinding,
    NativeActionBinding,
    NativeControlBinding,
)
from ..collectives import ForeignCollective

DEFAULT_SAFE_ACTIONS: tuple[str, ...] = ("set_learning_rate", "adjust_learning_rate")
_CONTROL_STATE_FIELDS = FOREIGN_CONTROL_STATE_FIELDS


@dataclass(slots=True)
class AppliedMutation:
    """Record of a mutation applied back onto the foreign trainer."""

    action: str
    value: Any
    target: str


@dataclass
class _WritebackHookChain:
    """Pickle-friendly ordered hooks for a single native write action."""

    callbacks: list[Callable[[Any], None]]

    def __call__(self, value: Any) -> None:
        for callback in self.callbacks:
            callback(value)


class _ForeignAdapterContext:
    """Attribute and cross-mixin method contract for ForeignTrainerAdapter mixins."""

    if TYPE_CHECKING:
        bridge: GenericTrainingBridge
        optimizer: Any | None
        trainer_args: Any | None
        apply_learning_rate: bool
        safe_actions: tuple[str, ...]
        writeback_hooks: dict[str, Callable[[Any], None]]
        distributed_sync: bool
        distributed_metric_reducer: Callable[[Sequence[Mapping[str, Any]]], Mapping[str, Any]] | None
        distributed_metric_reducer_id: str | None
        applied: list[AppliedMutation]
        learning_rate_binding: LearningRateBinding | None
        control_bindings: dict[str, NativeControlBinding | DataWeightsBinding | NativeActionBinding]
        capability_name: str
        distributed_collective: ForeignCollective | None
        _control_sequence: int
        _control_failed: bool
        _native_controls_restore_pending: bool
        _finishing: bool
        _native_training_session_active: bool
        _pending_finish_requested: bool
        _pending_finish_status: str | None

        def _rollback_tracks_action(self, action: str) -> bool: ...
        def _native_action_governance_issue(self, action: str) -> str | None: ...
        def _normalize_native_action(self, action: str, payload: Mapping[str, Any]) -> dict[str, Any] | None: ...
        def _hook_for(self, action: str) -> Callable[[Any], None] | None: ...
        def _optimizer_entries(self) -> tuple[Any, ...]: ...
        def _optimizer_param_groups(self) -> list[MutableMapping[str, Any]] | None: ...
        def capabilities(self) -> BackendCapabilities: ...
        def current_learning_rate(self) -> float | None: ...
        def _read_bound_control_values(self) -> dict[str, Any]: ...
        def _dist_info(self) -> tuple[bool, int, ForeignCollective | None]: ...
        def _writeback_contract(self) -> dict[str, Any]: ...
        def _control_payload(self, result: BridgeStepResult, *, save_checkpoint: bool) -> dict[str, Any]: ...
        def _restore_control_payload(self, result: BridgeStepResult, payload: dict[str, Any]) -> None: ...
        def apply_safe_mutations(self, result: BridgeStepResult) -> list[AppliedMutation]: ...
        def _replay_native_controls(self) -> list[AppliedMutation]: ...
        def _write_learning_rate(self, action: str, target_lr: float) -> list[AppliedMutation]: ...
        def _apply_non_lr_mutation(self, action: str, value: Any) -> list[AppliedMutation]: ...
