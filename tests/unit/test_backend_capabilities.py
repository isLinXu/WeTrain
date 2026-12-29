"""Capabilities describe executable targets; policy remains a separate gate."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from wetrain import (
    ActionCapability,
    AgentDecision,
    BackendCapabilities,
    BaseAgent,
    DataWeightsBinding,
    DistributedCheckpointCoordinator,
    Experiment,
    HumanSupervisor,
    InterventionPolicy,
    InterventionRule,
    LearningRateBinding,
    NativeControlBinding,
    UnsupportedActionError,
    WarmupLRAgent,
)
from wetrain.integrations import (
    ForeignTrainerAdapter,
    PyTorchLoopAdapter,
    build_hf_trainer_callback,
    build_llamafactory_callback,
    build_ms_swift_callback,
    build_unsloth_callback,
    build_yolo_adapter,
)


def experiment(tmp_path, *, target=0.05, max_calls=1):
    return (Experiment("capabilities").artifacts(tmp_path).optimizer("sgd", learning_rate=0.1)
            .goal(max_steps=10).agent(WarmupLRAgent(warmup_steps=1, target_lr=target))
            .interventions(InterventionPolicy.learning_rate(max_calls=max_calls)))


def test_capability_schema_canonicalizes_aliases_and_is_json_serializable():
    profile = BackendCapabilities("custom", [ActionCapability("set_learning_rate", True, "native.lr", verification="readback")])
    assert profile.for_action("adjust_learning_rate").supported
    payload = json.loads(json.dumps(profile.to_dict()))
    assert payload["schema_version"] == 2
    assert BackendCapabilities.from_dict(payload) == profile
    assert isinstance(profile.actions, tuple)
    with pytest.raises(UnsupportedActionError, match="No execution target"):
        profile.require("freeze_modules")


def test_distributed_checkpoint_coordinator_is_a_public_structural_protocol():
    class Coordinator:
        def coordinate_checkpoint_readiness(self, locally_ready: bool) -> bool:
            return locally_ready

    class MissingCoordinator:
        pass

    assert isinstance(Coordinator(), DistributedCheckpointCoordinator)
    assert not isinstance(MissingCoordinator(), DistributedCheckpointCoordinator)


def test_schema_v1_backend_capabilities_load_with_explicit_incomplete_contract():
    profile = BackendCapabilities.from_dict({
        "schema_version": 1,
        "name": "legacy",
        "actions": [{"action": "adjust_learning_rate", "supported": True, "target": "native.lr"}],
    })
    assert profile.for_action("adjust_learning_rate").write_point == "unspecified"
    assert profile.contract_issues() == [
        "observed_fields is empty",
        "stop_contract is unspecified",
        "recovery_contract is unspecified",
        "adjust_learning_rate write_point is unspecified",
    ]
    with pytest.raises(ValueError, match="Incomplete backend contract for legacy"):
        profile.require_complete_contract()


@pytest.mark.parametrize("version", [True, 1.0, "1", 3])
def test_capability_schema_version_requires_an_exact_supported_integer(version):
    with pytest.raises(ValueError, match="Unsupported backend capability schema version"):
        BackendCapabilities.from_dict({"schema_version": version, "name": "invalid", "actions": []})


def test_capability_schema_rejects_unknown_fields_and_malformed_action_rows():
    with pytest.raises(ValueError, match="Unknown backend capability fields: observed_field"):
        BackendCapabilities.from_dict({
            "schema_version": 2,
            "name": "typo",
            "actions": [],
            "observed_field": ["metrics.loss"],
        })

    with pytest.raises(TypeError, match="Each backend capability action must be a mapping"):
        BackendCapabilities.from_dict({"schema_version": 2, "name": "malformed", "actions": ["lr"]})


def test_foreign_capability_profile_declares_complete_runtime_contract(tmp_path):
    adapter = experiment(tmp_path).foreign_adapter(optimizer=SimpleNamespace(param_groups=[{"lr": 0.1}]))
    profile = adapter.capabilities()
    profile.require_complete_contract()
    assert profile.name == "foreign"
    assert profile.loop_owner == "framework"
    assert profile.checkpoint_owner == "framework"
    assert "metrics.*" in profile.observed_fields
    lr = profile.for_action("adjust_learning_rate")
    assert lr.write_point == "during_report_step_before_return_and_next_framework_update"
    assert "must propagate" in profile.stop_contract
    assert "authoritative native framework checkpoint" in profile.recovery_contract
    adapter.finish()


def test_foreign_data_weight_capability_declares_prefetch_dependent_consumption(tmp_path):
    weights = {"easy": 1.0, "hard": 0.0}
    binding = DataWeightsBinding(
        read=lambda: weights,
        write=lambda value: weights.update(value),
        target="trainer.batch_sampler.source_weights",
    )
    adapter = (
        Experiment("data-weight-capability")
        .artifacts(tmp_path)
        .goal(max_steps=1)
        .foreign_adapter(control_bindings={"adjust_data_weights": binding})
    )

    capability = adapter.capabilities().for_action("adjust_data_weights")

    assert capability.supported
    assert capability.verification == "readback"
    assert capability.write_point == "first_native_sampler_draw_after_write_prefetch_dependent"
    adapter.capabilities().require_complete_contract()
    adapter.finish(status="stopped")


def test_disabling_learning_rate_writeback_keeps_bound_data_controls_enabled(tmp_path):
    class ShiftToHardSourceAgent(BaseAgent):
        name = "shift-to-hard-source"

        def decide(self, graph, state):
            if state.step == 1:
                return AgentDecision(
                    "adjust_data_weights",
                    "focus the next native update on the hard source",
                    {"data_weights": {"easy": 0.0, "hard": 3.0}},
                )
            return None

        def apply(self, graph, mutations, decision):
            mutations.set_data_weights(decision.payload["data_weights"])

    native = {"weights": {"easy": 1.0, "hard": 0.0}}
    optimizer = SimpleNamespace(param_groups=[{"lr": 0.1}])
    experiment = (
        Experiment("disable-lr-only")
        .artifacts(tmp_path)
        .optimizer("sgd", learning_rate=0.1)
        .goal(primary_metric="loss", direction="min", max_steps=2)
        .interventions(
            InterventionPolicy(
                {"adjust_data_weights": InterventionRule(max_calls=1, cooldown_steps=0)}
            )
        )
        .agent(ShiftToHardSourceAgent())
    )
    adapter = experiment.foreign_adapter(
        optimizer=optimizer,
        apply_learning_rate=False,
        control_bindings={
            "adjust_data_weights": DataWeightsBinding(
                read=lambda: native["weights"],
                write=lambda value: native.update(weights=dict(value)),
                target="native_sampler.source_weights",
            )
        },
    )

    capabilities = adapter.capabilities()
    assert not capabilities.for_action("adjust_learning_rate").supported
    assert capabilities.for_action("adjust_data_weights").supported

    result = adapter.report_step({"loss": 1.0}, step=1, learning_rate=0.1, save_checkpoint=False)

    assert native["weights"] == {"easy": 0.0, "hard": 1.0}
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.1)
    assert adapter.bridge.intervention_tracker.counts == {"adjust_data_weights": 1}
    assert result.state.data["data_weights"] == native["weights"]
    assert adapter.applied[-1].action == "adjust_data_weights"
    adapter.finish(status="stopped")


def test_foreign_learning_rate_writeback_is_ready_for_the_next_native_update(tmp_path):
    optimizer = SimpleNamespace(param_groups=[{"lr": 0.1}])
    adapter = experiment(tmp_path).foreign_adapter(optimizer=optimizer)

    adapter.report_step({"loss": 1.0}, step=1, save_checkpoint=False)

    # report_step returns only after the governed mutation is installed; the caller's
    # next framework-owned update therefore consumes the new value.
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.05)
    assert adapter.capabilities().for_action("adjust_learning_rate").write_point == (
        "during_report_step_before_return_and_next_framework_update"
    )
    adapter.finish()


def test_builtin_foreign_adapters_publish_named_complete_capabilities(tmp_path):
    def make_bridge(name):
        return (
            Experiment(name)
            .optimizer("sgd", learning_rate=0.1)
            .goal(max_steps=2)
            .bridge()
        )

    def make_optimizer():
        return SimpleNamespace(param_groups=[{"lr": 0.1}])

    adapters = [
        ("pytorch-loop", PyTorchLoopAdapter(make_bridge("cap-pytorch"), optimizer=make_optimizer())),
        (
            "huggingface",
            build_hf_trainer_callback(make_bridge("cap-hf"), optimizer=make_optimizer()).adapter,
        ),
        ("llamafactory", build_llamafactory_callback(make_bridge("cap-llama"), optimizer=make_optimizer()).adapter),
        ("unsloth", build_unsloth_callback(make_bridge("cap-unsloth"), optimizer=make_optimizer()).adapter),
        ("ms_swift", build_ms_swift_callback(make_bridge("cap-swift"), optimizer=make_optimizer()).adapter),
        ("ultralytics-yolo", build_yolo_adapter(make_bridge("cap-yolo"), optimizer=make_optimizer()).adapter),
    ]

    for expected_name, adapter in adapters:
        profile = adapter.capabilities()
        assert profile.name == expected_name
        profile.require_complete_contract()
        adapter.finish()


def test_foreign_adapter_accepts_custom_capability_identity(tmp_path):
    custom = experiment(tmp_path).foreign_adapter(capability_name="my-training-loop")
    assert custom.capabilities().name == "my-training-loop"
    result = custom.report_step({"loss": 1.0}, step=1, save_checkpoint=False)
    assert result.state.diagnostics["backend_capabilities"]["name"] == "my-training-loop"
    custom.finish()
    with pytest.raises(ValueError, match="capability_name"):
        experiment(tmp_path).foreign_adapter(capability_name=" ")


def test_duplicate_aliases_are_rejected():
    with pytest.raises(ValueError, match="Duplicate"):
        BackendCapabilities("custom", (ActionCapability("set_learning_rate", True, "lr"),
                                       ActionCapability("adjust_learning_rate", True, "lr")))


@pytest.mark.parametrize("kwargs", [{"supported": "false"}, {"target": "none"}, {"verification": "guaranteed"}])
def test_invalid_capability_declarations_are_rejected(kwargs):
    config = {"action": "adjust_learning_rate", "supported": True, "target": "lr", **kwargs}
    with pytest.raises(ValueError):
        ActionCapability(**config)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"action": " "},
        {"action": " adjust_learning_rate"},
        {"target": " "},
        {"target": " native.lr "},
        {"write_point": " "},
    ],
)
def test_capability_identity_and_effect_fields_reject_whitespace_only_or_padded_values(kwargs):
    config = {"action": "adjust_learning_rate", "supported": True, "target": "native.lr", **kwargs}
    with pytest.raises(ValueError):
        ActionCapability(**config)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"name": " "},
        {"name": " foreign "},
        {"observed_fields": (" ",)},
        {"stop_contract": " "},
        {"recovery_contract": " "},
    ],
)
def test_backend_capability_contract_identity_fields_must_be_trimmed(kwargs):
    with pytest.raises(ValueError):
        BackendCapabilities(**{"name": "foreign", "actions": (), **kwargs})


def test_capability_sequences_reject_strings_and_unstable_iterators():
    with pytest.raises(TypeError, match="actions must be a list or tuple"):
        BackendCapabilities("foreign", iter(()))
    with pytest.raises(TypeError, match="observed_fields must be a list or tuple"):
        BackendCapabilities("foreign", (), observed_fields="metrics.loss")
    with pytest.raises(TypeError, match="observed_fields must be a sequence"):
        BackendCapabilities.from_dict({
            "schema_version": 2,
            "name": "foreign",
            "actions": [],
            "observed_fields": "metrics.loss",
        })


def test_foreign_without_native_target_blocks_before_review_or_count(tmp_path):
    adapter = experiment(tmp_path).foreign_adapter()
    adapter.bridge.supervisor = supervisor = HumanSupervisor(auto_approve=set())
    result = adapter.report_step({"loss": 1.0}, step=1)
    assert result.state.learning_rate == 0.1
    assert not adapter.applied and not supervisor.pending_reviews
    assert not adapter.bridge.intervention_tracker.counts
    assert any(event.kind == "capability_blocked" for event in result.events)
    assert not adapter.capabilities().for_action("adjust_learning_rate").supported
    with pytest.raises(UnsupportedActionError):
        adapter.bridge.set_learning_rate(0.02)
    adapter.finish()


def test_late_optimizer_binding_enables_native_capability(tmp_path):
    adapter = experiment(tmp_path).foreign_adapter()
    assert not adapter.capabilities().for_action("set_learning_rate").supported
    adapter.optimizer = SimpleNamespace(param_groups=[{"lr": 0.1}, {"lr": 0.01}])
    result = adapter.report_step({"loss": 1.0}, step=1)
    assert [group["lr"] for group in adapter.optimizer.param_groups] == pytest.approx([0.05, 0.005])
    assert result.state.diagnostics["backend_capabilities"]["loop_owner"] == "framework"
    assert adapter.capabilities().for_action("set_learning_rate").verification == "readback"
    adapter.finish()


def test_observation_only_adapter_cannot_modify_native_optimizer(tmp_path):
    optimizer = SimpleNamespace(param_groups=[{"lr": 0.1}])
    adapter = experiment(tmp_path).foreign_adapter(optimizer=optimizer, apply_learning_rate=False)
    adapter.report_step({"loss": 1.0}, step=1)
    assert optimizer.param_groups[0]["lr"] == 0.1
    assert adapter.bridge.state.learning_rate == 0.1
    assert not adapter.bridge.intervention_tracker.counts
    adapter.finish()


def test_capability_does_not_grant_policy_budget(tmp_path):
    optimizer = SimpleNamespace(param_groups=[{"lr": 0.1}])
    adapter = experiment(tmp_path, max_calls=0).foreign_adapter(optimizer=optimizer)
    assert adapter.capabilities().for_action("adjust_learning_rate").supported
    adapter.report_step({"loss": 1.0}, step=1)
    assert optimizer.param_groups[0]["lr"] == 0.1
    assert not adapter.bridge.intervention_tracker.counts
    adapter.finish()


def test_binding_drives_external_lr_and_reports_native_receipt(tmp_path):
    external = {"lr": 0.1}
    binding = LearningRateBinding(lambda: external["lr"], lambda value: external.update(lr=value), "custom.lr")
    adapter = experiment(tmp_path).foreign_adapter(learning_rate_binding=binding)
    adapter.report_step({"loss": 1.0}, step=1)
    assert external["lr"] == 0.05
    assert adapter.applied[-1].target == "custom.lr"
    assert adapter.bridge.intervention_tracker.counts == {"adjust_learning_rate": 1}
    adapter.finish()


@pytest.mark.parametrize(
    "action",
    [
        "adjust_max_grad_norm",
        "adjust_kl_coefficient",
        "adjust_entropy_coefficient",
        "adjust_scheduler_gamma",
        "set_data_curriculum",
        "set_hard_sample_weight",
    ],
)
def test_native_control_binding_rejects_negative_domain_values_before_write(action):
    target = {"value": 1.0}
    writes = []
    binding = NativeControlBinding(
        action=action,
        read=lambda: target["value"],
        write=lambda value: (writes.append(value), target.update(value=value)),
        target=f"native.{action}",
    )

    with pytest.raises(ValueError, match="non-negative"):
        binding.apply(-0.25)
    assert writes == []
    assert target["value"] == 1.0

    target["value"] = -0.25
    with pytest.raises(ValueError, match="non-negative"):
        binding.current()


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -0.1])
def test_invalid_binding_read_fails_before_write(tmp_path, value):
    writes = []
    binding = LearningRateBinding(lambda: value, writes.append)
    adapter = experiment(tmp_path).foreign_adapter(learning_rate_binding=binding)
    with pytest.raises(RuntimeError, match="finite and non-negative"):
        adapter.report_step({"loss": 1.0}, step=1)
    assert not writes
    assert adapter.bridge.state.status == "failed"
    adapter.finish()


@pytest.mark.parametrize("target,actual", [(0.05, 0.1), (1e-15, 0.0)])
def test_binding_noop_readback_failure_blocks_checkpoint_and_retry(tmp_path, monkeypatch, target, actual):
    class SetLR(BaseAgent):
        def decide(self, graph, state):
            return AgentDecision("adjust_learning_rate", "exact readback probe", {"learning_rate": target})

        def apply(self, graph, mutations, decision):
            mutations.set_learning_rate(decision.payload["learning_rate"])

    binding = LearningRateBinding(lambda: actual, lambda value: None)
    adapter = experiment(tmp_path, target=target).foreign_adapter(learning_rate_binding=binding)
    adapter.bridge.agents = [SetLR()]
    checkpoints = []
    monkeypatch.setattr(adapter.bridge, "save_checkpoint", lambda: checkpoints.append(True))
    with pytest.raises(RuntimeError, match="readback"):
        adapter.report_step({"loss": 1.0}, step=1)
    assert not checkpoints and not adapter.applied
    assert adapter.bridge.state.diagnostics["mutation_recovery_required"]
    with pytest.raises(RuntimeError, match="recovery is required"):
        adapter.report_step({"loss": 1.0}, step=2)
    assert adapter.finish().state.status == "failed"


def test_binding_and_optimizer_are_mutually_exclusive(tmp_path):
    with pytest.raises(ValueError, match="not both"):
        experiment(tmp_path).foreign_adapter(optimizer=SimpleNamespace(param_groups=[{"lr": 0.1}]),
                                            learning_rate_binding=LearningRateBinding(lambda: 0.1, lambda value: None))


def test_callback_only_lr_hook_is_declared_not_readback_verified(tmp_path):
    external = []
    adapter = experiment(tmp_path).foreign_adapter()
    adapter.register_writeback_hook("adjust_learning_rate", external.append)
    assert adapter.capabilities().for_action("set_learning_rate").verification == "declared"
    adapter.report_step({"loss": 1.0}, step=1)
    assert external == [0.05]
    assert [item.target for item in adapter.applied] == ["hook"]
    adapter.finish()


def test_trainer_argument_capability_reports_framework_dependent_consumption(tmp_path):
    adapter = ForeignTrainerAdapter(
        experiment(tmp_path).bridge(),
        trainer_args=SimpleNamespace(max_grad_norm=1.0),
        safe_actions=("adjust_max_grad_norm",),
    )

    capability = adapter.capabilities().for_action("adjust_max_grad_norm")

    assert capability.supported
    assert capability.target == "trainer_args.max_grad_norm"
    assert capability.verification == "declared"
    assert capability.write_point == "framework_dependent_trainer_args_consumption_after_report_step"
    adapter.finish()


def test_allowlist_alone_is_not_a_native_non_lr_target(tmp_path):
    adapter = ForeignTrainerAdapter(experiment(tmp_path).bridge(), safe_actions=("adjust_entropy_coefficient",))
    assert not adapter.capabilities().for_action("adjust_entropy_coefficient").supported
    with pytest.raises(UnsupportedActionError):
        adapter.bridge.mutations.set_entropy_coefficient(0.2)
    assert "entropy_coefficient" not in adapter.bridge.state.optimization
    received = []
    adapter.register_writeback_hook("adjust_entropy_coefficient", received.append)
    assert adapter.capabilities().for_action("adjust_entropy_coefficient").supported
    adapter.register_writeback_hook("freeze_modules", received.append)
    assert not adapter.capabilities().for_action("freeze_modules").supported
    adapter.finish()


def test_custom_backend_contract_checks_actual_compound_mutation(tmp_path):
    class Backend:
        def control_capabilities(self):
            return BackendCapabilities("custom", (ActionCapability("adjust_learning_rate", True, "control"),))

    class Mislabelled(BaseAgent):
        def decide(self, graph, state):
            return AgentDecision("adjust_learning_rate", "also changes optimizer", {"learning_rate": 0.05})

        def apply(self, graph, mutations, decision):
            mutations.switch_optimizer("adam")

    bridge = (Experiment("custom").artifacts(tmp_path).optimizer("sgd", learning_rate=0.1)
              .agent(Mislabelled())
              .interventions(InterventionPolicy(rules={
                  "adjust_learning_rate": InterventionRule(max_calls=2),
                  "switch_optimizer": InterventionRule(max_calls=2),
              }))
              .bridge(backend=Backend()))
    before = bridge.graph.snapshot()
    bridge.observe_step({"loss": 1.0}, step=1)
    assert bridge.graph.snapshot() == before
    assert not bridge.intervention_tracker.counts
    assert bridge.state.diagnostics["backend_capabilities"]["name"] == "custom"
    assert bridge.state.diagnostics["backend_contract_issues"] == [
        "observed_fields is empty",
        "stop_contract is unspecified",
        "recovery_contract is unspecified",
        "adjust_learning_rate write_point is unspecified",
    ]
    assert "cannot execute switch_optimizer" in bridge.state.diagnostics["agent_errors"][-1]["exception"]
    bridge.finish(run_agents=False)


def test_finish_does_not_claim_unsynchronized_native_mutation(tmp_path):
    external = {"lr": 0.1}
    binding = LearningRateBinding(lambda: external["lr"], lambda value: external.update(lr=value))
    adapter = experiment(tmp_path).foreign_adapter(learning_rate_binding=binding)
    adapter.report_step({"loss": 1.0}, step=1, run_agents=False)
    adapter.finish()
    assert external["lr"] == 0.1
    assert not adapter.bridge.intervention_tracker.counts
    assert not adapter.capabilities().for_action("adjust_learning_rate").supported


def test_foreign_provider_cannot_restore_only_control_checkpoint(tmp_path, monkeypatch):
    adapter = experiment(tmp_path).foreign_adapter(optimizer=SimpleNamespace(param_groups=[{"lr": 0.1}]))
    calls = []
    monkeypatch.setattr(adapter.bridge, "restore_latest_checkpoint", lambda: calls.append(True) or True)
    with pytest.raises(UnsupportedActionError, match="Framework owns checkpoint recovery"):
        adapter.bridge.agent_services().mutations.restore_latest_checkpoint()
    assert not calls
    adapter.finish()


def test_custom_capabilities_gate_actual_memory_provider(tmp_path, monkeypatch):
    class Backend:
        def control_capabilities(self):
            return BackendCapabilities("no-memory", ())

    bridge = Experiment("memory-capability").artifacts(tmp_path).bridge(backend=Backend())
    calls = []
    monkeypatch.setattr(bridge, "persist_memory", lambda: calls.append(True))
    with pytest.raises(UnsupportedActionError, match="persist_memory"):
        bridge.agent_services().mutations.persist_memory()
    assert not calls
    bridge.finish(run_agents=False)
