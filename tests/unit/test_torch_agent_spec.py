from __future__ import annotations

import json
from dataclasses import asdict

import pytest

from wetrain import AgentPolicyAdapter, BaseAgent, CompositeAgent, ReportAgent, TorchAgentSpec
from wetrain.torch.torch_agent_spec import (
    TorchAgentCodecRegistry,
    build_agent_from_spec,
    export_agent_spec,
    required_agent_codec_ids,
)


class ConfigurableCustomAgent(BaseAgent):
    name = "configurable-custom-agent"

    def __init__(self, threshold: float) -> None:
        self.threshold = float(threshold)
        self._set_checkpoint_config({"threshold": self.threshold})


class UnfingerprintedCustomAgent(BaseAgent):
    def __init__(self, threshold: float) -> None:
        self.threshold = threshold


def encode_custom_agent(agent: BaseAgent) -> dict[str, float]:
    assert type(agent) is ConfigurableCustomAgent
    return {"threshold": agent.threshold}


def build_custom_agent(config: dict[str, float]) -> BaseAgent:
    return ConfigurableCustomAgent(**config)


def build_wrong_custom_agent(_config: dict[str, float]) -> BaseAgent:
    return ConfigurableCustomAgent(0.25)


def registry() -> TorchAgentCodecRegistry:
    return TorchAgentCodecRegistry().register(
        "tests.configurable-custom-agent.v1",
        ConfigurableCustomAgent,
        encode_config=encode_custom_agent,
        build=build_custom_agent,
    )


def test_custom_agent_codec_roundtrips_through_json_native_spec() -> None:
    codecs = registry()
    spec = export_agent_spec(ConfigurableCustomAgent(0.75), agent_codecs=codecs)

    payload = json.loads(json.dumps(asdict(spec)))
    restored_spec = TorchAgentSpec.from_dict(payload)
    rebuilt = build_agent_from_spec(restored_spec, agent_codecs=codecs)

    assert restored_spec.codec_id == "tests.configurable-custom-agent.v1"
    assert restored_spec.config == {"threshold": 0.75}
    assert type(rebuilt) is ConfigurableCustomAgent
    assert rebuilt.threshold == 0.75
    assert required_agent_codec_ids([restored_spec]) == {"tests.configurable-custom-agent.v1"}


def test_custom_agent_codecs_work_inside_composite_agent_trees() -> None:
    codecs = registry()
    composed = CompositeAgent([ConfigurableCustomAgent(0.3), ReportAgent()], name="mixed-controller")

    spec = export_agent_spec(composed, agent_codecs=codecs)
    rebuilt = build_agent_from_spec(spec, agent_codecs=codecs)

    assert type(rebuilt) is CompositeAgent
    assert type(rebuilt.children[0]) is ConfigurableCustomAgent
    assert type(rebuilt.children[1]) is ReportAgent
    assert required_agent_codec_ids([spec]) == {"tests.configurable-custom-agent.v1"}


def test_custom_agent_codec_keeps_policy_adapter_configuration_separate() -> None:
    codecs = registry()
    agent = ConfigurableCustomAgent(0.6)
    AgentPolicyAdapter(agent=agent, learning_rate=0.2, history_window=4)

    spec = export_agent_spec(agent, agent_codecs=codecs)
    rebuilt = build_agent_from_spec(spec, agent_codecs=codecs)

    assert rebuilt.checkpoint_config()["agent"] == {"threshold": 0.6}
    assert rebuilt.checkpoint_config()["policy_adapter"] == spec.policy_adapter


def test_custom_codec_requires_explicit_registry_and_checkpoint_identity() -> None:
    spec = export_agent_spec(ConfigurableCustomAgent(0.4), agent_codecs=registry())

    with pytest.raises(ValueError, match="pass agent_codecs explicitly"):
        build_agent_from_spec(spec)

    wrong_codecs = TorchAgentCodecRegistry().register(
        "tests.configurable-custom-agent.v1",
        ConfigurableCustomAgent,
        encode_config=encode_custom_agent,
        build=build_wrong_custom_agent,
    )
    with pytest.raises(ValueError, match=r"checkpoint_config\(\)\['agent'\] identity"):
        build_agent_from_spec(spec, agent_codecs=wrong_codecs)


def test_custom_agent_must_declare_static_constructor_configuration() -> None:
    codecs = TorchAgentCodecRegistry().register(
        "tests.unfingerprinted.v1",
        UnfingerprintedCustomAgent,
        encode_config=lambda agent: {"threshold": agent.threshold},
        build=lambda config: UnfingerprintedCustomAgent(**config),
    )

    with pytest.raises(ValueError, match="_set_checkpoint_config"):
        export_agent_spec(UnfingerprintedCustomAgent(0.2), agent_codecs=codecs)


def test_worker_subset_checks_only_required_builder_picklability() -> None:
    codecs = registry().register(
        "tests.unused.local-builder.v1",
        UnfingerprintedCustomAgent,
        encode_config=lambda agent: {"threshold": agent.threshold},
        build=lambda config: UnfingerprintedCustomAgent(**config),
    )

    worker_codecs = codecs.worker_subset({"tests.configurable-custom-agent.v1"})
    assert worker_codecs.codec_ids == {"tests.configurable-custom-agent.v1"}

    with pytest.raises(ValueError, match="spawn-picklable"):
        codecs.worker_subset({"tests.unused.local-builder.v1"})


def test_codec_configuration_must_be_json_native() -> None:
    class Opaque:
        def __deepcopy__(self, _memo):
            return self

    class OpaqueConfigAgent(ConfigurableCustomAgent):
        def __init__(self) -> None:
            super().__init__(0.1)
            self._set_checkpoint_config({"opaque": Opaque()})

    def encode_opaque(_agent: BaseAgent) -> dict[str, object]:
        return {"opaque": _agent.checkpoint_config()["agent"]["opaque"]}

    codecs = TorchAgentCodecRegistry().register(
        "tests.opaque-config.v1",
        OpaqueConfigAgent,
        encode_config=encode_opaque,
        build=lambda _config: OpaqueConfigAgent(),
    )

    with pytest.raises(TypeError, match="non-JSON value"):
        export_agent_spec(OpaqueConfigAgent(), agent_codecs=codecs)
