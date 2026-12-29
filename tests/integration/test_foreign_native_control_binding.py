from __future__ import annotations

from types import SimpleNamespace

from wetrain import (
    AgentDecision,
    BaseAgent,
    Experiment,
    GradientClipAgent,
    InterventionPolicy,
    InterventionRule,
    NativeControlBinding,
    NumericLimit,
)
from wetrain.integrations import ForeignTrainerAdapter


def make_experiment(tmp_path):
    return (
        Experiment("foreign-native-control-binding")
        .artifacts(tmp_path)
        .optimizer("sgd", learning_rate=0.1)
        .goal(primary_metric="loss", direction="min", max_steps=2)
        .interventions(
            InterventionPolicy(
                {
                    "adjust_max_grad_norm": InterventionRule(
                        max_calls=1,
                        numeric_limits={"max_grad_norm": NumericLimit(min_value=0.0, max_value=1.0)},
                    )
                }
            )
        )
        .agent(GradientClipAgent(max_norm=0.5, trigger_norm=1.0))
    )


def test_foreign_sidecar_restores_active_rollback_watch_and_agent_feedback(tmp_path) -> None:
    class RollbackRecordingAgent(BaseAgent):
        name = "foreign-rollback-agent"

        def __init__(self) -> None:
            self.outcomes = []

        def decide(self, graph, state):
            if state.step == 1:
                return AgentDecision(
                    action="adjust_learning_rate",
                    reason="watch the governed update",
                    payload={"learning_rate": 0.5},
                )
            return None

        def apply(self, graph, mutations, decision) -> None:
            mutations.set_learning_rate(decision.payload["learning_rate"])

        def reflect(self, outcome) -> None:
            self.outcomes.append(outcome)

    def build_adapter():
        agent = RollbackRecordingAgent()
        experiment = (
            Experiment("foreign-rollback-watch")
            .artifacts(tmp_path)
            .optimizer("sgd", learning_rate=0.1)
            .goal(primary_metric="loss", direction="min", max_steps=4)
            .interventions(InterventionPolicy.learning_rate(max_calls=1, cooldown_steps=0))
            .rollback(window_steps=1, magnitude_guard_factor=None)
            .agent(agent)
        )
        optimizer = SimpleNamespace(param_groups=[{"lr": 0.1}])
        return experiment.foreign_adapter(optimizer=optimizer), agent

    source, source_agent = build_adapter()
    source.report_step({"loss": 1.0}, step=1, learning_rate=0.1, save_checkpoint=False)
    source_guard = source.bridge.active_rollback_guard()
    assert len(source_guard.pending) == 1, source.bridge.state.diagnostics
    assert source.bridge.intervention_tracker.counts == {"adjust_learning_rate": 1}
    assert source.optimizer.param_groups[0]["lr"] == 0.5
    source.publish_checkpoint(step=1, required=True)

    sidecar = source.bridge.checkpoint_manager.load_step(1)
    assert sidecar is not None
    assert len(sidecar["rollback_state"]["pending"]) == 1

    resumed, resumed_agent = build_adapter()
    resumed.restore_checkpoint(step=1)

    restored_guard = resumed.bridge.active_rollback_guard()
    assert len(restored_guard.pending) == 1
    pending = restored_guard.pending[0]
    assert pending.agent is resumed_agent
    assert pending.timeline_id == resumed.bridge.state.timeline_id
    assert pending.snapshot.graph.get("optimizer").config["learning_rate"] == 0.1
    assert resumed.restore_native_controls()
    assert resumed.optimizer.param_groups[0]["lr"] == 0.5

    resumed.report_step({"loss": 2.0}, step=2, learning_rate=0.5, save_checkpoint=False)
    assert len(restored_guard.pending) == 0
    assert resumed.bridge.graph.get("optimizer").config["learning_rate"] == 0.1
    assert resumed.optimizer.param_groups[0]["lr"] == 0.1
    assert len(resumed_agent.outcomes) == 1
    assert resumed_agent.outcomes[0].rolled_back is True


def test_native_scalar_binding_changes_the_next_external_training_update(tmp_path) -> None:
    exp = make_experiment(tmp_path)
    native_config: dict[str, float | None] = {"max_grad_norm": None}
    binding = NativeControlBinding(
        action="set_max_grad_norm",
        read=lambda: native_config["max_grad_norm"],
        write=lambda value: native_config.update(max_grad_norm=value),
        target="toy_trainer.max_grad_norm",
    )
    adapter = exp.foreign_adapter(control_bindings={"adjust_max_grad_norm": binding})

    weight = 0.0
    for step, target in enumerate((10.0, 10.0), start=1):
        loss = (weight - target) ** 2
        gradient = 2.0 * (weight - target)
        gradient_norm = abs(gradient)
        threshold = native_config["max_grad_norm"]
        if threshold is not None and gradient_norm > threshold:
            gradient *= threshold / gradient_norm
        weight -= 0.1 * gradient
        adapter.report_step(
            {"loss": loss, "gradient_norm": gradient_norm},
            step=step,
            learning_rate=0.1,
            save_checkpoint=False,
        )

    reference_weight = 0.0
    for step, target in enumerate((10.0, 10.0), start=1):
        gradient = 2.0 * (reference_weight - target)
        if step == 2:
            gradient *= 0.5 / abs(gradient)
        reference_weight -= 0.1 * gradient

    assert weight == reference_weight
    assert native_config["max_grad_norm"] == 0.5
    assert adapter.capabilities().for_action("adjust_max_grad_norm").verification == "readback"
    assert adapter.applied[0].target == "toy_trainer.max_grad_norm"
    assert adapter.bridge.intervention_tracker.counts == {"adjust_max_grad_norm": 1}
    adapter.finish()


def test_sidecar_restore_replays_governed_native_scalar_after_native_checkpoint(tmp_path) -> None:
    native_config: dict[str, float | None] = {"max_grad_norm": None}

    def binding() -> NativeControlBinding:
        return NativeControlBinding(
            action="adjust_max_grad_norm",
            read=lambda: native_config["max_grad_norm"],
            write=lambda value: native_config.update(max_grad_norm=value),
            target="toy_trainer.max_grad_norm",
        )

    source = make_experiment(tmp_path).foreign_adapter(
        control_bindings={"adjust_max_grad_norm": binding()}
    )
    source.report_step({"loss": 100.0, "gradient_norm": 20.0}, step=1)
    assert native_config["max_grad_norm"] == 0.5

    # The framework checkpoint can predate a mutation made by a later callback.
    native_config["max_grad_norm"] = 1.0
    resumed = make_experiment(tmp_path).foreign_adapter(
        control_bindings={"adjust_max_grad_norm": binding()}
    )
    resumed.restore_checkpoint(step=1)
    records = resumed.restore_native_controls()

    assert native_config["max_grad_norm"] == 0.5
    assert [(item.action, item.value, item.target) for item in records] == [
        ("adjust_max_grad_norm", 0.5, "toy_trainer.max_grad_norm")
    ]
    assert resumed.bridge.intervention_tracker.counts == {"adjust_max_grad_norm": 1}
    assert resumed.restore_native_controls() == []


def test_sidecar_restore_fails_closed_when_a_governed_native_target_is_missing(tmp_path) -> None:
    native_config: dict[str, float | None] = {"max_grad_norm": None}
    source_binding = NativeControlBinding(
        action="adjust_max_grad_norm",
        read=lambda: native_config["max_grad_norm"],
        write=lambda value: native_config.update(max_grad_norm=value),
        target="toy_trainer.max_grad_norm",
    )
    source = make_experiment(tmp_path).foreign_adapter(
        control_bindings={"adjust_max_grad_norm": source_binding}
    )
    source.report_step({"loss": 100.0, "gradient_norm": 20.0}, step=1)

    resumed = make_experiment(tmp_path).foreign_adapter()
    resumed.restore_checkpoint(step=1)
    try:
        resumed.restore_native_controls()
    except RuntimeError as exc:
        assert "cannot execute adjust_max_grad_norm" in str(exc)
    else:
        raise AssertionError("recovery without the governed native target must fail")

    assert resumed.bridge.state.diagnostics["mutation_recovery_required"]
    assert resumed.bridge.state.status == "failed"


def test_native_scalar_readback_failure_blocks_checkpoint_publication(tmp_path, monkeypatch) -> None:
    exp = make_experiment(tmp_path)
    binding = NativeControlBinding(
        action="adjust_max_grad_norm",
        read=lambda: 1.0,
        write=lambda value: None,
        target="toy_trainer.max_grad_norm",
    )
    adapter = ForeignTrainerAdapter(bridge=exp.bridge(), control_bindings={binding.action: binding})
    published = []
    monkeypatch.setattr(adapter.bridge, "save_checkpoint", lambda: published.append(True))

    try:
        adapter.report_step(
            {"loss": 100.0, "gradient_norm": 20.0},
            step=1,
            learning_rate=0.1,
        )
    except RuntimeError as exc:
        assert "readback does not match" in str(exc)
    else:
        raise AssertionError("a no-op native setter must fail readback")

    assert not published
    assert not adapter.applied
    assert adapter.bridge.state.diagnostics["mutation_recovery_required"]
    adapter.finish()


def test_native_scalar_binding_is_reported_in_structured_control_state(tmp_path) -> None:
    exp = make_experiment(tmp_path)
    native_config = {"max_grad_norm": 0.75}
    binding = NativeControlBinding(
        action="adjust_max_grad_norm",
        read=lambda: native_config["max_grad_norm"],
        write=lambda value: native_config.update(max_grad_norm=value),
        target="toy_trainer.max_grad_norm",
    )
    adapter = exp.foreign_adapter()
    adapter.register_control_binding(binding)

    result = adapter.report_step({"loss": 1.0}, step=1, learning_rate=0.1, save_checkpoint=False)

    assert result.state.optimization["max_grad_norm"] == 0.75
    assert result.state.diagnostics["backend_capabilities"]["actions"]
    native_config["max_grad_norm"] = None
    cleared = adapter.report_step(
        {"loss": 0.9}, step=2, learning_rate=0.1, run_agents=False, save_checkpoint=False
    )
    assert cleared.state.optimization["max_grad_norm"] is None
    adapter.finish()


def test_native_scheduler_binding_can_execute_through_the_common_mutation_surface(tmp_path) -> None:
    class SetSchedulerGamma(BaseAgent):
        name = "set-native-scheduler-gamma"

        def decide(self, graph, state):
            return AgentDecision(
                action="adjust_scheduler_gamma",
                reason="exercise a bound scheduler control",
                payload={"gamma": 0.5},
            )

        def apply(self, graph, mutations, decision):
            mutations.set_scheduler_gamma(float(decision.payload["gamma"]))

    exp = (
        Experiment("foreign-native-scheduler-binding")
        .artifacts(tmp_path)
        .optimizer("sgd", learning_rate=0.1)
        .goal(primary_metric="loss", direction="min", max_steps=1)
        .interventions(
            InterventionPolicy(
                {"adjust_scheduler_gamma": InterventionRule(max_calls=1, numeric_limits={"gamma": NumericLimit(0, 1)})}
            )
        )
        .agent(SetSchedulerGamma())
    )
    native_scheduler = {"gamma": 1.0}
    binding = NativeControlBinding(
        action="adjust_scheduler_gamma",
        read=lambda: native_scheduler["gamma"],
        write=lambda value: native_scheduler.update(gamma=value),
        target="toy_scheduler.gamma",
    )
    adapter = exp.foreign_adapter(backend=object(), control_bindings={binding.action: binding})

    adapter.report_step({"loss": 1.0}, step=1, learning_rate=0.1, save_checkpoint=False)

    assert native_scheduler["gamma"] == 0.5
    assert adapter.applied[0].target == "toy_scheduler.gamma"
    assert adapter.bridge.intervention_tracker.counts == {"adjust_scheduler_gamma": 1}
    adapter.finish()
