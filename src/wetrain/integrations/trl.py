"""Thin WeTrain control-plane callback for HuggingFace ``trl`` (GRPO / DPO / PPO).

``trl`` owns the HuggingFace ``Trainer`` loop, DeepSpeed/FSDP/Accelerate backend,
and checkpoints. ``TRLControlCallback`` stays strictly thin:
normalize TRL log dicts (``kl``, ``rewards/margins``, ``reward``, ``completion_length``,
``loss``) -> delegate to :class:`ForeignTrainerAdapter` -> governed LR write-back
to the optimizer -> set ``control.should_training_stop = True`` when stopped.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from wetrain.core.bridge import GenericTrainingBridge
from wetrain.governance.pre_commit_gate import PreCommitDecision, PreCommitGate
from wetrain.integrations._rl_base import normalize_aliased_metrics
from wetrain.integrations.foreign import ForeignTrainerAdapter

if TYPE_CHECKING:
    _BaseCallback = object
else:
    try:
        from transformers import TrainerCallback as _BaseCallback
    except Exception:  # Optional Transformers installation may be unavailable.
        _BaseCallback = object


_TRL_METRIC_ALIASES: dict[str, str] = {
    "rewards/margins": "dpo/margin",
    "rewards/accuracies": "dpo/accuracy",
    "rewards/chosen": "dpo/chosen_reward",
    "rewards/rejected": "dpo/rejected_reward",
    "kl": "kl",
    "objective/kl": "kl",
    "reward": "reward",
    "completion_length": "mean_response_tokens",
    "grad_norm": "grad_norm",
}


def normalize_trl_metrics(logs: Mapping[str, Any], *, drop_non_finite: bool = True) -> dict[str, float]:
    """Extract numeric metrics from a TRL ``on_log`` dict plus canonical aliases."""
    return normalize_aliased_metrics(logs, _TRL_METRIC_ALIASES, drop_non_finite=drop_non_finite)


class TRLControlCallback(_BaseCallback):
    """Thin WeTrain control-plane callback for TRL ``GRPOTrainer`` / ``DPOTrainer``."""

    def __init__(
        self,
        bridge: GenericTrainingBridge,
        *,
        optimizer: Any = None,
        apply_learning_rate: bool = True,
        pre_commit_gate: PreCommitGate | None = None,
    ) -> None:
        super().__init__()
        self.bridge = bridge
        self.apply_learning_rate = bool(apply_learning_rate)
        self.pre_commit_gate = pre_commit_gate
        self._optimizer = optimizer
        self._adapter = ForeignTrainerAdapter(
            bridge,
            optimizer=optimizer,
            apply_learning_rate=apply_learning_rate,
        )
        self._should_stop = False
        self._last_pre_commit: PreCommitDecision | None = None

    @property
    def should_stop(self) -> bool:
        return self._should_stop

    @property
    def last_pre_commit(self) -> PreCommitDecision | None:
        return self._last_pre_commit

    def _bind_optimizer_if_needed(self, optimizer: Any) -> None:
        if self._optimizer is None and optimizer is not None:
            self._optimizer = optimizer
            self._adapter = ForeignTrainerAdapter(
                self.bridge,
                optimizer=optimizer,
                apply_learning_rate=self.apply_learning_rate,
            )

    def on_log(
        self,
        args: Any,
        state: Any,
        control: Any,
        logs: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> Any:
        """Observe TRL step metrics, sync governed LR, and propagate ``should_stop``."""
        del args
        if not logs:
            return control

        self._bind_optimizer_if_needed(kwargs.get("optimizer"))
        step = int(getattr(state, "global_step", 0))
        if self.pre_commit_gate is not None:
            gate_metrics = normalize_trl_metrics(logs, drop_non_finite=False)
            self._last_pre_commit = self.pre_commit_gate.evaluate(step=step, metrics=gate_metrics)

        metrics = normalize_trl_metrics(logs)
        if not metrics:
            return control

        outcome = self._adapter.report_step(step=step, metrics=metrics)
        if getattr(outcome, "should_stop", False):
            self._should_stop = True
            if control is not None and hasattr(control, "should_training_stop"):
                control.should_training_stop = True

        return control

    def on_train_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
        del args, state, kwargs
        self._adapter.finish()
        return control


def build_trl_callback(
    bridge: GenericTrainingBridge,
    *,
    optimizer: Any = None,
    apply_learning_rate: bool = True,
    pre_commit_gate: PreCommitGate | None = None,
) -> TRLControlCallback:
    """Factory helper for :class:`TRLControlCallback`."""
    return TRLControlCallback(
        bridge,
        optimizer=optimizer,
        apply_learning_rate=apply_learning_rate,
        pre_commit_gate=pre_commit_gate,
    )


__all__ = [
    "TRLControlCallback",
    "build_trl_callback",
    "normalize_trl_metrics",
]
