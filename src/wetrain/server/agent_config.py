"""Build explicitly configured agents for the REST API.

Third-party Agent code is registered by trusted server-side Python code. REST
clients can select a registered name and JSON options, but cannot import or
execute arbitrary code.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from copy import deepcopy
from dataclasses import dataclass
from threading import RLock
from typing import Any

from wetrain.core.goal import Goal

_AGENT_FIELDS: dict[str, frozenset[str]] = {
    "AdaptiveLRAgent": frozenset({
        "patience", "reduce_factor", "min_delta", "min_lr", "metric", "direction", "window", "threshold_mode", "min_steps",
    }),
    "FrozenLRAgent": frozenset({"rates"}),
    "WarmupLRAgent": frozenset({"warmup_steps", "start_lr", "target_lr"}),
    "GradientHealthAgent": frozenset({"max_gradient_norm", "reduce_factor", "min_lr", "cooldown_steps"}),
    "EarlyStoppingAgent": frozenset({
        "metric", "direction", "patience", "min_delta", "min_steps", "reset_on_lr_decay",
    }),
    "MemoryAgent": frozenset(),
    "ReportAgent": frozenset(),
    # Uses the server's environment-configured client. Credentials and endpoints
    # are intentionally not accepted in the experiment request body.
    "LLMAdvisorAgent": frozenset({
        "trigger_every_steps", "min_lr", "max_lr", "max_retries", "retry_base_delay",
        "token_budget", "min_call_interval",
    }),
}

AgentFactory = Callable[[dict[str, Any], Goal], Any]


@dataclass(frozen=True, slots=True)
class _AgentFactoryRegistration:
    factory: AgentFactory
    fields: frozenset[str]


_AGENT_FACTORY_LOCK = RLock()
_AGENT_FACTORIES: dict[str, _AgentFactoryRegistration] = {}


def register_agent_factory(
    name: str,
    factory: AgentFactory,
    *,
    fields: Iterable[str] = (),
) -> None:
    """Register a trusted, in-process Agent factory for REST experiments.

    ``factory`` receives a fresh options dictionary and a copy of the active
    ``Goal``. Its returned Agent must implement ``observe``, ``decide`` and
    ``apply``. Registration only exposes the declared JSON option names; it
    does not provide a way for remote clients to submit Python code.
    """
    if not isinstance(name, str) or not name or name.strip() != name:
        raise ValueError("agent factory name must be a non-empty string without surrounding whitespace")
    if not all(part.isidentifier() for part in name.split(".")):
        raise ValueError("agent factory name must contain only identifier segments separated by dots")
    if not callable(factory):
        raise TypeError("agent factory must be callable")
    if isinstance(fields, str):
        raise TypeError("agent factory fields must be a collection of field names")
    try:
        allowed_fields = frozenset(fields)
    except TypeError as exc:
        raise TypeError("agent factory fields must be a collection of field names") from exc
    if any(not isinstance(field, str) or not field.isidentifier() or field == "type" for field in allowed_fields):
        raise ValueError("agent factory fields must be identifiers and cannot include 'type'")
    if name in _AGENT_FIELDS:
        raise ValueError(f"agent factory name {name!r} is reserved for a built-in Agent")
    with _AGENT_FACTORY_LOCK:
        if name in _AGENT_FACTORIES:
            raise ValueError(f"agent factory {name!r} is already registered")
        _AGENT_FACTORIES[name] = _AgentFactoryRegistration(factory=factory, fields=allowed_fields)


def unregister_agent_factory(name: str) -> bool:
    """Remove a registered factory; already-created experiments are unaffected."""
    with _AGENT_FACTORY_LOCK:
        return _AGENT_FACTORIES.pop(name, None) is not None


def list_agent_types() -> dict[str, tuple[str, ...]]:
    """Return the REST-configurable Agent names and their allowed fields."""
    with _AGENT_FACTORY_LOCK:
        catalog = {name: fields for name, fields in _AGENT_FIELDS.items()}
        catalog.update({name: registration.fields for name, registration in _AGENT_FACTORIES.items()})
    return {name: tuple(sorted(fields)) for name, fields in sorted(catalog.items())}


def build_agents(configs: list[dict[str, Any]], goal: Goal) -> list[Any]:
    """Construct configured agents and reject unknown types or ignored options."""
    agents: list[Any] = []
    for index, config in enumerate(configs):
        if not isinstance(config, dict):
            raise ValueError(f"agents[{index}] must be an object")
        agent_type = config.get("type")
        if not isinstance(agent_type, str):
            raise ValueError(f"agents[{index}] has unsupported type {agent_type!r}")
        with _AGENT_FACTORY_LOCK:
            registration = _AGENT_FACTORIES.get(agent_type)
        allowed_fields = _AGENT_FIELDS.get(agent_type)
        if allowed_fields is None and registration is None:
            raise ValueError(f"agents[{index}] has unsupported type {agent_type!r}")
        if registration is not None:
            allowed_fields = registration.fields
        assert allowed_fields is not None
        extra = set(config) - {"type"} - allowed_fields
        if extra:
            raise ValueError(f"agents[{index}] has unsupported fields for {agent_type}: {sorted(extra)}")
        options = {key: value for key, value in config.items() if key != "type"}
        try:
            if registration is None:
                agents.append(_construct_agent(agent_type, options, goal))
            else:
                agent = registration.factory(deepcopy(options), deepcopy(goal))
                _validate_registered_agent(agent, agent_type)
                agents.append(agent)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"agents[{index}] has invalid {agent_type} configuration: {exc}") from exc
    return agents


def _validate_registered_agent(agent: Any, agent_type: str) -> None:
    missing = [method for method in ("observe", "decide", "apply") if not callable(getattr(agent, method, None))]
    if missing:
        raise ValueError(f"registered Agent {agent_type!r} must implement callable methods: {', '.join(missing)}")


def _construct_agent(agent_type: str, options: dict[str, Any], goal: Goal) -> Any:
    if agent_type == "AdaptiveLRAgent":
        from wetrain.agents import AdaptiveLRAgent

        options.setdefault("patience", 5)
        return AdaptiveLRAgent(**options)
    if agent_type == "FrozenLRAgent":
        from wetrain.agents import FrozenLRAgent

        return FrozenLRAgent(**options)
    if agent_type == "WarmupLRAgent":
        from wetrain.orchestration.agent_safety import WarmupLRAgent

        options.setdefault("warmup_steps", 5)
        return WarmupLRAgent(**options)
    if agent_type == "GradientHealthAgent":
        from wetrain.orchestration.agent_safety import GradientHealthAgent

        options.setdefault("max_gradient_norm", 50.0)
        return GradientHealthAgent(**options)
    if agent_type == "EarlyStoppingAgent":
        from wetrain.orchestration.agent_safety import EarlyStoppingAgent

        options.setdefault("metric", goal.primary_metric)
        options.setdefault("direction", goal.direction)
        options.setdefault("patience", 10)
        return EarlyStoppingAgent(**options)
    if agent_type == "MemoryAgent":
        from wetrain.agents import MemoryAgent

        return MemoryAgent()
    if agent_type == "ReportAgent":
        from wetrain.agents import ReportAgent

        return ReportAgent()
    if agent_type == "LLMAdvisorAgent":
        from wetrain.agents import LLMAdvisorAgent

        return LLMAdvisorAgent(**options)
    raise ValueError(f"unsupported agent type {agent_type!r}")
