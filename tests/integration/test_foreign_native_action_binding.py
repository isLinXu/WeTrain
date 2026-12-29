from __future__ import annotations

from math import isfinite

import pytest

from wetrain import (
    AgentDecision,
    BaseAgent,
    Experiment,
    InterventionPolicy,
    InterventionRule,
    NativeActionBinding,
    NumericLimit,
)

ACTION = "set_loss_temperature"


class LossTemperatureAgent(BaseAgent):
    name = "loss-temperature-agent"

    def __init__(self, *, every_step: bool = False) -> None:
        self.every_step = every_step

    def decide(self, graph, state):
        if state.step == 1 or self.every_step:
            return AgentDecision(
                action=ACTION,
                reason="use the governed native loss temperature",
                payload={"temperature": 0.5},
            )
        return None

    def apply(self, graph, mutations, decision) -> None:
        mutations.apply_native_action(decision.payload)


def make_binding(
    config: dict[str, float],
    *,
    binding_id: str = "toy.loss-temperature.v1",
    accept_string: bool = False,
):
    def normalize(payload):
        if set(payload) != {"temperature"}:
            raise ValueError("temperature payload must contain exactly one field")
        value = payload["temperature"]
        accepted_types = (int, float, str) if accept_string else (int, float)
        if isinstance(value, bool) or not isinstance(value, accepted_types):
            raise ValueError("temperature must be numeric")
        value = float(value)
        if not isfinite(value) or not 0.1 <= value <= 2.0:
            raise ValueError("temperature must be between 0.1 and 2.0")
        return {"temperature": value}

    return NativeActionBinding(
        action=ACTION,
        read=lambda: {"temperature": config["temperature"]},
        write=lambda value: config.update(temperature=value["temperature"]),
        normalize=normalize,
        target="toy_trainer.loss_temperature",
        binding_id=binding_id,
        write_point="after_report_before_next_native_update",
    )


def make_experiment(tmp_path, *, max_calls: int | None = 1, agent=None, name="foreign-native-action"):
    experiment = (
        Experiment(name)
        .artifacts(tmp_path)
        .optimizer("sgd", learning_rate=0.1)
        .goal(primary_metric="loss", direction="min", max_steps=4)
        .agent(agent or LossTemperatureAgent())
    )
    if max_calls is not None:
        experiment.interventions(
            InterventionPolicy(
                {
                    ACTION: InterventionRule(
                        max_calls=max_calls,
                        cooldown_steps=0,
                        numeric_limits={"temperature": NumericLimit(min_value=0.1, max_value=2.0)},
                    )
                }
            )
        )
    return experiment


def test_custom_native_action_changes_the_next_external_training_update(tmp_path) -> None:
    native = {"temperature": 1.0}
    adapter = make_experiment(tmp_path).foreign_adapter(
        control_bindings={ACTION: make_binding(native)}
    )

    weight = 0.0
    observed = []
    for step, target in enumerate((1.0, 1.0), start=1):
        temperature = native["temperature"]
        gradient = 2.0 * (weight - target) * temperature
        weight -= 0.1 * gradient
        result = adapter.report_step(
            {"loss": (weight - target) ** 2},
            step=step,
            learning_rate=0.1,
            save_checkpoint=False,
        )
        observed.append(temperature)

    reference = 0.0
    for temperature in (1.0, 0.5):
        reference -= 0.1 * (2.0 * (reference - 1.0) * temperature)

    assert weight == reference
    assert observed == [1.0, 0.5]
    assert native["temperature"] == 0.5
    assert result.mutations == []
    assert adapter.applied[0].action == ACTION
    assert adapter.applied[0].value == {"temperature": 0.5}
    assert adapter.applied[0].target == "toy_trainer.loss_temperature"
    capability = adapter.capabilities().for_action(ACTION)
    assert capability.supported is True
    assert capability.verification == "readback"
    assert capability.write_point == "after_report_before_next_native_update"
    assert adapter.bridge.intervention_tracker.counts == {ACTION: 1}


def test_custom_native_action_requires_a_finite_policy_budget(tmp_path) -> None:
    native = {"temperature": 1.0}
    no_policy = make_experiment(tmp_path, max_calls=None, name="custom-action-no-policy")
    adapter = no_policy.foreign_adapter(control_bindings={ACTION: make_binding(native)})
    assert adapter.capabilities().for_action(ACTION).supported is False
    assert "InterventionPolicy" in adapter.capabilities().for_action(ACTION).reason

    unbounded_policy = make_experiment(tmp_path, max_calls=None, name="custom-action-unbounded-policy")
    unbounded_policy.interventions(InterventionPolicy({ACTION: InterventionRule(max_calls=None)}))
    unbounded = unbounded_policy.foreign_adapter(control_bindings={ACTION: make_binding(native)})
    assert unbounded.capabilities().for_action(ACTION).supported is False
    assert "max_calls" in unbounded.capabilities().for_action(ACTION).reason


def test_custom_native_action_budget_blocks_later_decisions(tmp_path) -> None:
    native = {"temperature": 1.0}
    agent = LossTemperatureAgent(every_step=True)
    adapter = make_experiment(tmp_path, agent=agent, name="custom-action-budget").foreign_adapter(
        control_bindings={ACTION: make_binding(native)}
    )

    adapter.report_step({"loss": 1.0}, step=1, save_checkpoint=False)
    second = adapter.report_step({"loss": 0.9}, step=2, save_checkpoint=False)

    assert native["temperature"] == 0.5
    assert second.mutations == []
    assert adapter.bridge.intervention_tracker.counts == {ACTION: 1}
    assert adapter.bridge.state.status == "running"


def test_agent_cannot_substitute_a_different_native_action_payload(tmp_path) -> None:
    native = {"temperature": 1.0}

    class PayloadSubstitutionAgent(LossTemperatureAgent):
        def apply(self, graph, mutations, decision) -> None:
            mutations.apply_native_action({"temperature": 1.5})

    adapter = make_experiment(
        tmp_path,
        agent=PayloadSubstitutionAgent(),
        name="custom-action-payload-substitution",
    ).foreign_adapter(control_bindings={ACTION: make_binding(native)})

    result = adapter.report_step({"loss": 1.0}, step=1, save_checkpoint=False)

    assert native["temperature"] == 1.0
    assert result.state.status == "running"
    assert result.mutations == []
    assert adapter.bridge.state.diagnostics["agent_errors"][0]["phase"] == "apply"


def test_governance_reviews_the_normalized_native_action_payload(tmp_path) -> None:
    native = {"temperature": 1.0}

    class StringPayloadAgent(LossTemperatureAgent):
        def decide(self, graph, state):
            return AgentDecision(ACTION, "normalize string input", {"temperature": "0.5"})

    adapter = make_experiment(
        tmp_path,
        agent=StringPayloadAgent(),
        name="custom-action-normalized-review",
    ).foreign_adapter(control_bindings={ACTION: make_binding(native, accept_string=True)})

    result = adapter.report_step({"loss": 1.0}, step=1, save_checkpoint=False)

    assert native["temperature"] == 0.5
    assert result.last_mutation is not None
    assert result.last_mutation.value == {"temperature": 0.5}
    assert adapter.bridge.intervention_tracker.counts == {ACTION: 1}


def test_retained_agent_mutation_view_expires_after_apply(tmp_path) -> None:
    native = {"temperature": 1.0}

    class RetainingAgent(LossTemperatureAgent):
        def apply(self, graph, mutations, decision) -> None:
            self.retained_view = mutations
            mutations.apply_native_action(decision.payload)

    agent = RetainingAgent()
    adapter = make_experiment(
        tmp_path,
        agent=agent,
        name="custom-action-expired-view",
    ).foreign_adapter(control_bindings={ACTION: make_binding(native)})
    adapter.report_step({"loss": 1.0}, step=1, save_checkpoint=False)

    with pytest.raises(RuntimeError, match="only while applying"):
        agent.retained_view.apply_native_action({"temperature": 0.5})

    assert native["temperature"] == 0.5
    assert adapter.bridge.intervention_tracker.counts == {ACTION: 1}


def test_custom_native_action_replays_after_native_checkpoint_restore(tmp_path) -> None:
    native = {"temperature": 1.0}
    source = make_experiment(tmp_path, name="custom-action-resume").foreign_adapter(
        control_bindings={ACTION: make_binding(native)}
    )
    source.report_step({"loss": 1.0}, step=1)
    assert native["temperature"] == 0.5

    # Simulate restoring a framework checkpoint written before the WeTrain action.
    native["temperature"] = 1.0
    resumed = make_experiment(tmp_path, name="custom-action-resume").foreign_adapter(
        control_bindings={ACTION: make_binding(native)}
    )
    resumed.restore_checkpoint(step=1)
    assert resumed.restore_native_controls()

    assert native["temperature"] == 0.5
    assert resumed.bridge.state.diagnostics["foreign_native_action_controls"][ACTION] == {
        "binding_id": "toy.loss-temperature.v1",
        "value": {"temperature": 0.5},
    }


def test_custom_native_action_restore_rejects_binding_identity_drift(tmp_path) -> None:
    native = {"temperature": 1.0}
    source = make_experiment(tmp_path, name="custom-action-binding-drift").foreign_adapter(
        control_bindings={ACTION: make_binding(native)}
    )
    source.report_step({"loss": 1.0}, step=1)

    resumed = make_experiment(tmp_path, name="custom-action-binding-drift").foreign_adapter(
        control_bindings={ACTION: make_binding(native, binding_id="toy.loss-temperature.v2")}
    )
    resumed.restore_checkpoint(step=1)
    with pytest.raises(RuntimeError, match="binding identity"):
        resumed.restore_native_controls()


def test_custom_native_action_readback_mismatch_fails_closed(tmp_path) -> None:
    native = {"temperature": 1.0}
    binding = make_binding(native)
    mismatching_binding = NativeActionBinding(
        action=binding.action,
        read=binding.read,
        write=lambda value: native.update(temperature=round(value["temperature"], 1)),
        normalize=binding.normalize,
        target=binding.target,
        binding_id=binding.binding_id,
        write_point=binding.write_point,
    )

    class MismatchingAgent(LossTemperatureAgent):
        def decide(self, graph, state):
            return AgentDecision(ACTION, "request a non-round value", {"temperature": 0.55})

    experiment = make_experiment(
        tmp_path,
        agent=MismatchingAgent(),
        name="custom-action-readback-mismatch",
    )
    adapter = experiment.foreign_adapter(control_bindings={ACTION: mismatching_binding})
    with pytest.raises(RuntimeError, match="readback"):
        adapter.report_step({"loss": 1.0}, step=1, save_checkpoint=False)

    assert native["temperature"] == 0.6
    assert adapter.bridge.state.status == "failed"
    assert adapter.bridge.state.diagnostics["mutation_recovery_required"] is True


def test_native_action_binding_cannot_claim_rollback_without_compensation(tmp_path) -> None:
    native = {"temperature": 1.0}
    experiment = make_experiment(tmp_path, name="custom-action-rollback")
    experiment.rollback(actions={ACTION})

    with pytest.raises(ValueError, match="no compensation contract"):
        experiment.foreign_adapter(control_bindings={ACTION: make_binding(native)})


def test_custom_native_action_binding_rejects_non_json_and_non_idempotent_values() -> None:
    config = {"value": 0.0}
    binding = NativeActionBinding(
        action="set_custom_knob",
        read=lambda: {"value": config["value"]},
        write=lambda value: config.update(value),
        normalize=lambda payload: {"value": float(payload["value"])},
        target="toy.knob",
        binding_id="toy.knob.v1",
        write_point="before_next_update",
    )
    with pytest.raises(ValueError, match="non-JSON"):
        binding.normalize_value({"value": object()})

    counter = {"calls": 0}

    def non_idempotent(payload):
        counter["calls"] += 1
        return {"value": counter["calls"]}

    bad_binding = NativeActionBinding(
        action="set_custom_knob",
        read=lambda: {"value": 0},
        write=lambda _value: None,
        normalize=non_idempotent,
        target="toy.knob",
        binding_id="toy.knob.v1",
        write_point="before_next_update",
    )
    with pytest.raises(ValueError, match="idempotent"):
        bad_binding.normalize_value({"value": 1})
