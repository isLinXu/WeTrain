"""Safe Agent serialization for PyTorch execution specs.

Execution specs cross a process boundary, so they contain JSON-native Agent
options and stable codec identifiers. Python classes and pickled Agent
instances are never accepted from the spec itself.
"""

from __future__ import annotations

import pickle
from collections.abc import Callable, Iterable
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, cast

from ..agents.base import BaseAgent
from ..ops.specs import TorchAgentSpec


@dataclass(frozen=True, slots=True)
class TorchAgentCodec:
    """Explicit trusted-code boundary for one custom Agent type.

    ``encode_config`` runs in the exporting process. ``build`` runs during
    parent-side preflight and in each spawned worker; keep it deterministic and
    side-effect-free. It must also be importable and pickleable for
    :func:`run_distributed_spec`.
    """

    codec_id: str
    agent_type: type[BaseAgent]
    encode_config: Callable[[BaseAgent], dict[str, Any]] | None
    build: Callable[[dict[str, Any]], BaseAgent]


class TorchAgentCodecRegistry:
    """Registry for JSON-configured custom Agents used by Torch execution specs.

    A spec stores only ``codec_id`` and JSON-native configuration. Python code
    is supplied out of band by the caller and is never imported from the spec.
    """

    def __init__(self) -> None:
        self._codecs_by_id: dict[str, TorchAgentCodec] = {}
        self._codec_ids_by_type: dict[type[BaseAgent], str] = {}

    def register(
        self,
        codec_id: str,
        agent_type: type[BaseAgent],
        *,
        encode_config: Callable[[BaseAgent], dict[str, Any]],
        build: Callable[[dict[str, Any]], BaseAgent],
    ) -> "TorchAgentCodecRegistry":
        """Register a stable identifier and exact Agent type with its codec."""
        if not isinstance(codec_id, str) or not codec_id.strip() or codec_id != codec_id.strip():
            raise ValueError("Torch Agent codec_id must be a non-empty, whitespace-trimmed string")
        if not isinstance(agent_type, type) or not issubclass(agent_type, BaseAgent) or agent_type is BaseAgent:
            raise TypeError("Torch Agent codec agent_type must be a concrete BaseAgent subclass")
        if not callable(encode_config) or not callable(build):
            raise TypeError("Torch Agent codec encode_config and build must be callable")
        if codec_id in self._codecs_by_id:
            raise ValueError(f"Torch Agent codec id {codec_id!r} is already registered")
        if agent_type in self._codec_ids_by_type:
            existing = self._codec_ids_by_type[agent_type]
            raise ValueError(
                f"Torch Agent type {agent_type.__module__}.{agent_type.__qualname__} "
                f"is already registered as codec {existing!r}"
            )
        codec = TorchAgentCodec(codec_id, agent_type, encode_config, build)
        self._codecs_by_id[codec_id] = codec
        self._codec_ids_by_type[agent_type] = codec_id
        return self

    @property
    def codec_ids(self) -> frozenset[str]:
        return frozenset(self._codecs_by_id)

    def codec_for_agent(self, agent: BaseAgent) -> TorchAgentCodec | None:
        codec_id = self._codec_ids_by_type.get(type(agent))
        return self._codecs_by_id.get(codec_id) if codec_id is not None else None

    def get(self, codec_id: str) -> TorchAgentCodec:
        try:
            return self._codecs_by_id[codec_id]
        except KeyError as exc:
            raise ValueError(f"No custom Agent codec registered for codec_id {codec_id!r}") from exc

    def worker_subset(self, codec_ids: Iterable[str]) -> "TorchAgentCodecRegistry":
        """Return only required codecs, omitting parent-only encoders."""
        worker_registry = TorchAgentCodecRegistry()
        for codec_id in sorted(set(codec_ids)):
            codec = self.get(codec_id)
            worker_registry._codecs_by_id[codec_id] = TorchAgentCodec(
                codec_id=codec.codec_id,
                agent_type=codec.agent_type,
                encode_config=None,
                build=codec.build,
            )
            worker_registry._codec_ids_by_type[codec.agent_type] = codec_id
        try:
            pickle.dumps(worker_registry)
        except Exception as exc:  # noqa: BLE001
            raise ValueError(
                "Custom Agent codecs used by distributed specs must be spawn-picklable; "
                "define the Agent class and build function at module scope."
            ) from exc
        return worker_registry


def _qualified_agent_type(agent_type: type[BaseAgent]) -> str:
    return f"{agent_type.__module__}.{agent_type.__qualname__}"


def required_agent_codec_ids(specs: Iterable[TorchAgentSpec]) -> set[str]:
    """Collect custom codec identifiers from Agent trees in an execution spec."""
    codec_ids: set[str] = set()

    def visit(spec: TorchAgentSpec) -> None:
        if spec.codec_id is not None:
            codec_ids.add(spec.codec_id)
        for child in spec.children:
            visit(child)

    for item in specs:
        visit(TorchAgentSpec.from_dict(item))
    return codec_ids


def _custom_agent_config(agent: BaseAgent, config: Any, *, codec_id: str) -> dict[str, Any]:
    if not isinstance(config, dict):
        raise TypeError(f"Torch Agent codec {codec_id!r} must encode configuration as a mapping")
    checkpoint_config = agent.checkpoint_config()
    if not isinstance(checkpoint_config, dict) or "agent" not in checkpoint_config:
        raise ValueError(
            f"Custom Agent {type(agent).__module__}.{type(agent).__qualname__} must declare static "
            "constructor configuration with BaseAgent._set_checkpoint_config(...) before spec export."
        )
    declared_config = checkpoint_config["agent"]
    if not isinstance(declared_config, dict) or declared_config != config:
        raise ValueError(
            f"Custom Agent codec {codec_id!r} configuration must match the Agent's "
            "checkpoint_config()['agent'] identity."
        )
    return deepcopy(config)


def _agent_builders() -> dict[str, Callable[..., BaseAgent]]:
    from ..agents import (
        AdaptiveLRAgent,
        CurriculumAgent,
        ExponentialSmoothingLRAgent,
        FreezeModuleAgent,
        FrozenLRAgent,
        GradientClipAgent,
        GradientNoiseScaleAgent,
        HardSampleMiningAgent,
        InjectLoRAAgent,
        MemoryAgent,
        MultivariateCovarianceAgent,
        RecoveryAgent,
        RemoveLoRAAgent,
        ReportAgent,
        SchedulerGammaAgent,
        SharedPhaseAwareLRAgent,
        StageMachineAgent,
        SwitchOptimizerAgent,
        UnfreezeModuleAgent,
    )
    from ..orchestration.agent_safety import (
        EarlyStoppingAgent,
        GradientExplosionGuard,
        GradientHealthAgent,
        LossSpikeRollbackAgent,
        PlateauLRDecayAgent,
        WarmupLRAgent,
    )
    from ..orchestration.rl_agents import EntropyCollapseAgent, KLDivergenceGuard, RewardCollapseRollbackAgent

    return {
        cls.__name__: cls
        for cls in (
            AdaptiveLRAgent,
            CurriculumAgent,
            EarlyStoppingAgent,
            EntropyCollapseAgent,
            ExponentialSmoothingLRAgent,
            FreezeModuleAgent,
            FrozenLRAgent,
            GradientClipAgent,
            GradientExplosionGuard,
            GradientHealthAgent,
            GradientNoiseScaleAgent,
            HardSampleMiningAgent,
            InjectLoRAAgent,
            KLDivergenceGuard,
            LossSpikeRollbackAgent,
            MemoryAgent,
            MultivariateCovarianceAgent,
            PlateauLRDecayAgent,
            RemoveLoRAAgent,
            RecoveryAgent,
            ReportAgent,
            RewardCollapseRollbackAgent,
            SchedulerGammaAgent,
            SharedPhaseAwareLRAgent,
            StageMachineAgent,
            SwitchOptimizerAgent,
            UnfreezeModuleAgent,
            WarmupLRAgent,
        )
    }


def _checkpoint_components(agent: BaseAgent) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Extract declared Agent options and a trusted adapter's static options."""
    from ..agents.policy import AgentPolicyAdapter

    checkpoint_config = agent.checkpoint_config()
    if checkpoint_config is None:
        return {}, None
    if not isinstance(checkpoint_config, dict) or set(checkpoint_config) - {"agent", "policy_adapter"}:
        raise ValueError(f"Torch execution specs cannot serialize {type(agent).__name__} configuration safely.")

    config = checkpoint_config.get("agent", {})
    if not isinstance(config, dict):
        raise TypeError(f"{type(agent).__name__}.checkpoint_config()['agent'] must be a mapping")
    adapter = getattr(agent, "_policy_adapter", None)
    adapter_config = checkpoint_config.get("policy_adapter")
    if adapter is None:
        if adapter_config is not None:
            raise ValueError(f"{type(agent).__name__} declares an unbound policy adapter")
        return config, None
    if type(adapter) is not AgentPolicyAdapter or not isinstance(adapter_config, dict):
        raise ValueError("Torch execution specs only support the built-in AgentPolicyAdapter configuration.")
    if adapter_config != adapter.checkpoint_config():
        raise ValueError(f"{type(agent).__name__} policy-adapter configuration is inconsistent")
    return config, adapter_config


def _attach_policy_adapter(agent: BaseAgent, options: dict[str, Any] | None) -> BaseAgent:
    if options is None:
        return agent
    from ..agents.policy import AgentPolicyAdapter

    allowed = {
        "learning_rate",
        "history_window",
        "min_reduce_factor",
        "max_reduce_factor",
        "min_patience",
        "max_patience",
        "min_cooldown_steps",
        "max_cooldown_steps",
        "enable_positive_reinforcement",
    }
    extra = set(options) - allowed
    if extra:
        raise ValueError(f"Unsupported AgentPolicyAdapter options in Torch spec: {sorted(extra)}")
    try:
        adapter = AgentPolicyAdapter(agent=agent, **options)
        adapter.validate_checkpoint_state(adapter.checkpoint_state())
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"Invalid AgentPolicyAdapter configuration in Torch execution spec: {exc}") from exc
    return agent


def export_agent_spec(
    agent: BaseAgent,
    *,
    agent_codecs: TorchAgentCodecRegistry | None = None,
) -> TorchAgentSpec:
    """Represent a built-in or explicitly registered Agent as JSON-native configuration."""
    from ..orchestration.composite import ChainedAgent, CompositeAgent

    if type(agent) in {CompositeAgent, ChainedAgent}:
        composed = cast(CompositeAgent | ChainedAgent, agent)
        _config, adapter_config = _checkpoint_components(agent)
        return TorchAgentSpec(
            agent_type=type(agent).__name__,
            config={"name": composed.name},
            children=[export_agent_spec(child, agent_codecs=agent_codecs) for child in composed.children],
            policy_adapter=adapter_config,
        )

    builder = _agent_builders().get(type(agent).__name__)
    if builder is not None and type(agent) is builder:
        config, adapter_config = _checkpoint_components(agent)
        return TorchAgentSpec(
            agent_type=type(agent).__name__,
            config=config,
            policy_adapter=adapter_config,
        )

    codec = agent_codecs.codec_for_agent(agent) if agent_codecs is not None else None
    if codec is None:
        raise ValueError(
            f"Torch execution specs do not support Agent type {type(agent).__module__}.{type(agent).__qualname__}; "
            "register a TorchAgentCodec to reconstruct custom Agents across processes."
        )
    if codec.encode_config is None:
        raise ValueError(f"Torch Agent codec {codec.codec_id!r} has no parent-side configuration encoder")
    try:
        encoded_config = codec.encode_config(agent)
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"Torch Agent codec {codec.codec_id!r} failed to encode configuration: {exc}") from exc
    config = _custom_agent_config(agent, encoded_config, codec_id=codec.codec_id)
    _config, adapter_config = _checkpoint_components(agent)
    return TorchAgentSpec(
        agent_type=_qualified_agent_type(type(agent)),
        config=config,
        policy_adapter=adapter_config,
        codec_id=codec.codec_id,
    )


def build_agent_from_spec(
    spec: TorchAgentSpec,
    *,
    agent_codecs: TorchAgentCodecRegistry | None = None,
) -> BaseAgent:
    """Reconstruct an allowlisted or registered Agent; never import from the spec."""
    spec = TorchAgentSpec.from_dict(spec)
    if spec.codec_id is not None:
        if spec.agent_type in {"CompositeAgent", "ChainedAgent"} or spec.children:
            raise ValueError("Custom Agent codec specs must describe a leaf Agent")
        if agent_codecs is None:
            raise ValueError(
                f"Torch execution spec requires custom Agent codec {spec.codec_id!r}; "
                "pass agent_codecs explicitly to the runner."
            )
        codec = agent_codecs.get(spec.codec_id)
        if spec.agent_type != _qualified_agent_type(codec.agent_type):
            raise ValueError(
                f"Torch Agent codec {spec.codec_id!r} is registered for "
                f"{_qualified_agent_type(codec.agent_type)}, not {spec.agent_type!r}"
            )
        if codec.agent_type in _agent_builders().values():
            raise ValueError("Built-in Agents cannot be reconstructed through a custom Torch Agent codec")
        try:
            agent = codec.build(deepcopy(spec.config))
        except Exception as exc:  # noqa: BLE001
            raise ValueError(f"Torch Agent codec {spec.codec_id!r} failed to build an Agent: {exc}") from exc
        if type(agent) is not codec.agent_type:
            raise TypeError(
                f"Torch Agent codec {spec.codec_id!r} must build exactly "
                f"{_qualified_agent_type(codec.agent_type)}"
            )
        _custom_agent_config(agent, spec.config, codec_id=spec.codec_id)
        if codec.encode_config is not None:
            try:
                rebuilt_config = codec.encode_config(agent)
            except Exception as exc:  # noqa: BLE001
                raise ValueError(f"Torch Agent codec {spec.codec_id!r} failed to verify configuration: {exc}") from exc
            if rebuilt_config != spec.config:
                raise ValueError(f"Torch Agent codec {spec.codec_id!r} did not preserve its encoded configuration")
        _config, attached_adapter = _checkpoint_components(agent)
        if attached_adapter is not None:
            raise ValueError(
                f"Torch Agent codec {spec.codec_id!r} build function must return an Agent without a bound policy adapter"
            )
        return _attach_policy_adapter(agent, spec.policy_adapter)

    if spec.agent_type in {"CompositeAgent", "ChainedAgent"}:
        from ..orchestration.composite import ChainedAgent, CompositeAgent

        if set(spec.config) - {"name"}:
            raise ValueError(f"Invalid {spec.agent_type} configuration: only the 'name' option is supported")
        name = spec.config.get("name")
        if name is not None and (not isinstance(name, str) or not name.strip()):
            raise ValueError(f"Invalid {spec.agent_type} configuration: name must be a non-empty string or null")
        if not spec.children:
            raise ValueError(f"Invalid {spec.agent_type} configuration: at least one child Agent is required")
        children = [build_agent_from_spec(child, agent_codecs=agent_codecs) for child in spec.children]
        composition_builder = CompositeAgent if spec.agent_type == "CompositeAgent" else ChainedAgent
        try:
            composed_agent = composition_builder(children, name=name)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"Invalid {spec.agent_type} configuration in Torch execution spec: {exc}") from exc
        return _attach_policy_adapter(composed_agent, spec.policy_adapter)

    if spec.children:
        raise ValueError(f"Leaf Agent {spec.agent_type!r} cannot contain child Agents")
    builder = _agent_builders().get(spec.agent_type)
    if builder is None:
        raise ValueError(f"Unsupported built-in Agent type in Torch execution spec: {spec.agent_type!r}")
    config = dict(spec.config)
    if spec.agent_type == "SwitchOptimizerAgent":
        optimizer_kwargs = config.pop("optimizer_kwargs", {})
        if not isinstance(optimizer_kwargs, dict) or any(not isinstance(key, str) for key in optimizer_kwargs):
            raise ValueError("Invalid SwitchOptimizerAgent configuration: optimizer_kwargs must be an object")
        overlap = set(config) & set(optimizer_kwargs)
        if overlap:
            raise ValueError(
                "Invalid SwitchOptimizerAgent configuration: optimizer_kwargs conflicts with "
                f"named options {sorted(overlap)}"
            )
        config.update(optimizer_kwargs)
    try:
        agent = builder(**config)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"Invalid {spec.agent_type} configuration in Torch execution spec: {exc}") from exc
    return _attach_policy_adapter(agent, spec.policy_adapter)
