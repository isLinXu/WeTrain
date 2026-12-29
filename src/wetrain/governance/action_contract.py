"""Canonical metadata for governed training actions.

This module is the shared source for action aliases and cross-layer facts that
must agree between governance, Agent mutation views, recovery gates, and
framework-neutral write-back. It does not register arbitrary backend handlers;
``wetrain.backends.action_registry`` serves that separate purpose.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType


@dataclass(frozen=True, slots=True)
class ActionContract:
    """Stable metadata shared by the training control-plane layers."""

    name: str
    aliases: tuple[str, ...] = ()
    intervention_required: bool = False
    dependencies: tuple[str, ...] = ()
    mutation_method: str | None = None
    agent_forwarded: bool = False
    foreign_state_field: tuple[str, str] | None = None
    foreign_trainer_args: tuple[str, ...] = ()
    foreign_writeback: bool = False
    recovery_exempt: bool = False


_CONTRACTS = (
    ActionContract(
        "adjust_learning_rate",
        aliases=("set_learning_rate",),
        intervention_required=True,
        mutation_method="set_learning_rate",
        agent_forwarded=True,
        foreign_writeback=True,
    ),
    ActionContract(
        "switch_optimizer",
        intervention_required=True,
        dependencies=("adjust_learning_rate",),
        mutation_method="switch_optimizer",
        agent_forwarded=True,
    ),
    ActionContract(
        "adjust_scheduler_gamma",
        aliases=("set_scheduler_gamma",),
        intervention_required=True,
        mutation_method="set_scheduler_gamma",
        agent_forwarded=True,
        foreign_state_field=("optimization", "scheduler_gamma"),
        foreign_writeback=True,
    ),
    ActionContract("freeze_modules", intervention_required=True, mutation_method="freeze_modules", agent_forwarded=True),
    ActionContract(
        "unfreeze_modules", intervention_required=True, mutation_method="unfreeze_modules", agent_forwarded=True
    ),
    ActionContract(
        "inject_lora",
        aliases=("inject_adapters",),
        intervention_required=True,
        mutation_method="inject_adapters",
        agent_forwarded=True,
    ),
    ActionContract(
        "remove_lora",
        aliases=("remove_adapters",),
        intervention_required=True,
        mutation_method="remove_adapters",
        agent_forwarded=True,
    ),
    ActionContract(
        "set_data_curriculum",
        intervention_required=True,
        mutation_method="set_data_curriculum",
        agent_forwarded=True,
        foreign_state_field=("data", "difficulty_scale"),
        foreign_writeback=True,
    ),
    ActionContract(
        "set_hard_sample_weight",
        intervention_required=True,
        mutation_method="set_hard_sample_weight",
        agent_forwarded=True,
        foreign_state_field=("data", "hard_sample_weight"),
        foreign_writeback=True,
    ),
    ActionContract(
        "adjust_max_grad_norm",
        aliases=("set_max_grad_norm",),
        intervention_required=True,
        mutation_method="set_max_grad_norm",
        agent_forwarded=True,
        foreign_state_field=("optimization", "max_grad_norm"),
        foreign_trainer_args=("max_grad_norm",),
        foreign_writeback=True,
    ),
    ActionContract(
        "adjust_kl_coefficient",
        aliases=("set_kl_coefficient",),
        intervention_required=True,
        mutation_method="set_kl_coefficient",
        agent_forwarded=True,
        foreign_state_field=("optimization", "kl_coefficient"),
        foreign_trainer_args=("kl_coef", "beta", "kl_coefficient"),
        foreign_writeback=True,
    ),
    ActionContract(
        "adjust_entropy_coefficient",
        aliases=("set_entropy_coefficient",),
        intervention_required=True,
        mutation_method="set_entropy_coefficient",
        agent_forwarded=True,
        foreign_state_field=("optimization", "entropy_coefficient"),
        foreign_trainer_args=("entropy_coeff", "entropy_coefficient", "ent_coef"),
        foreign_writeback=True,
    ),
    ActionContract(
        "adjust_data_weights",
        aliases=("set_data_weights",),
        intervention_required=True,
        mutation_method="set_data_weights",
        agent_forwarded=True,
        foreign_state_field=("data", "data_weights"),
        foreign_writeback=True,
    ),
    ActionContract(
        "restore_checkpoint",
        intervention_required=True,
        mutation_method="restore_latest_checkpoint",
        agent_forwarded=True,
        recovery_exempt=True,
    ),
    ActionContract("stop_training", recovery_exempt=True),
    ActionContract("early_stop", recovery_exempt=True),
    ActionContract("record_report", recovery_exempt=True),
    ActionContract(
        "persist_memory",
        mutation_method="persist_memory",
        agent_forwarded=True,
        recovery_exempt=True,
    ),
)


def _build_contract_map() -> Mapping[str, ActionContract]:
    contracts = {contract.name: contract for contract in _CONTRACTS}
    if len(contracts) != len(_CONTRACTS):
        raise RuntimeError("ActionContract names must be unique")

    aliases: dict[str, str] = {}
    for contract in _CONTRACTS:
        for alias in contract.aliases:
            if alias in contracts or alias in aliases:
                raise RuntimeError(f"ActionContract alias is duplicated: {alias}")
            aliases[alias] = contract.name
        for dependency in contract.dependencies:
            if dependency not in contracts:
                raise RuntimeError(
                    f"ActionContract {contract.name} has unknown dependency {dependency}"
                )
    return MappingProxyType(contracts)


ACTION_CONTRACTS = _build_contract_map()
ACTION_ALIASES: Mapping[str, str] = MappingProxyType(
    {
        alias: contract.name
        for contract in ACTION_CONTRACTS.values()
        for alias in contract.aliases
    }
)

INTERVENTION_REQUIRED_ACTIONS = frozenset(
    contract.name for contract in ACTION_CONTRACTS.values() if contract.intervention_required
)
INTERVENTION_ACTION_DEPENDENCIES: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        contract.name: contract.dependencies
        for contract in ACTION_CONTRACTS.values()
        if contract.dependencies
    }
)
RECOVERY_EXEMPT_ACTIONS = frozenset(
    contract.name for contract in ACTION_CONTRACTS.values() if contract.recovery_exempt
)
AGENT_FORWARDED_METHODS = frozenset(
    contract.mutation_method
    for contract in ACTION_CONTRACTS.values()
    if contract.agent_forwarded and contract.mutation_method is not None
) | {"learning_rate"}
FOREIGN_CONTROL_STATE_FIELDS: Mapping[str, tuple[str, str]] = MappingProxyType(
    {
        contract.name: contract.foreign_state_field
        for contract in ACTION_CONTRACTS.values()
        if contract.foreign_state_field is not None
    }
)
FOREIGN_TRAINER_ARGS: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        contract.name: contract.foreign_trainer_args
        for contract in ACTION_CONTRACTS.values()
        if contract.foreign_trainer_args
    }
)
FOREIGN_WRITEBACK_ACTIONS = frozenset(
    contract.name for contract in ACTION_CONTRACTS.values() if contract.foreign_writeback
)


def canonical_action(action: str) -> str:
    """Return the canonical name for a public training action alias."""

    return ACTION_ALIASES.get(action, action)
