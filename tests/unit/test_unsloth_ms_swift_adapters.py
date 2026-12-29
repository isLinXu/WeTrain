"""Unsloth / MS-Swift adapter unit coverage (offline, no heavy deps)."""

from __future__ import annotations

from types import SimpleNamespace

from wetrain import AdaptiveLRAgent, Experiment, InterventionPolicy
from wetrain.integrations import (
    SWIFT_CALLBACK_KEY,
    attach_ms_swift_callback,
    attach_unsloth_callback,
    build_ms_swift_callback,
    build_unsloth_callback,
    make_ms_swift_callback_class,
)


def test_unsloth_callback_observes_and_tags_framework(tmp_path) -> None:
    optimizer = SimpleNamespace(param_groups=[{"lr": 1e-3}])
    exp = (
        Experiment("unsloth-unit")
        .artifacts(tmp_path)
        .optimizer("adamw", learning_rate=1e-3)
        .goal(primary_metric="loss", direction="min", max_steps=4)
        .interventions(
            InterventionPolicy.learning_rate(max_calls=3, cooldown_steps=1, min_lr=1e-6, max_lr=1e-2)
        )
        .agent(AdaptiveLRAgent(patience=1, reduce_factor=0.5, min_delta=0.0))
    )
    callback = build_unsloth_callback(exp.bridge(), optimizer=optimizer)

    class _T:
        def __init__(self) -> None:
            self.callbacks: list = []

        def add_callback(self, cb: object) -> None:
            self.callbacks.append(cb)

    trainer = _T()
    attach_unsloth_callback(trainer, callback)
    state = SimpleNamespace(global_step=1, epoch=0.1)
    control = SimpleNamespace(should_training_stop=False, should_epoch_stop=False)
    callback.on_log(None, state, control, logs={"loss": 1.0, "learning_rate": 1e-3}, optimizer=optimizer)
    assert callback.last_result is not None
    assert callback.last_result.state.diagnostics.get("framework") == "unsloth"
    assert callback.adapter.optimizer is optimizer


def test_ms_swift_callback_and_optional_class(tmp_path) -> None:
    optimizer = SimpleNamespace(param_groups=[{"lr": 2e-4}])
    exp = (
        Experiment("swift-unit")
        .artifacts(tmp_path)
        .optimizer("adamw", learning_rate=2e-4)
        .goal(primary_metric="loss", direction="min", max_steps=3)
    )
    bridge = exp.bridge()
    callback = build_ms_swift_callback(bridge, optimizer=optimizer)

    class _T:
        def __init__(self) -> None:
            self.callbacks: list = []

        def add_callback(self, cb: object) -> None:
            self.callbacks.append(cb)

    attach_ms_swift_callback(_T(), callback)
    state = SimpleNamespace(global_step=2, epoch=0.2)
    control = SimpleNamespace(should_training_stop=False, should_epoch_stop=False)
    callback.on_log(None, state, control, logs={"loss": 0.5}, optimizer=optimizer)
    assert callback.last_result is not None
    assert callback.last_result.state.diagnostics.get("framework") == "ms_swift"
    assert SWIFT_CALLBACK_KEY == "wetrain"

    # Class factory requires transformers; skip shape-check if missing.
    import importlib.util

    if importlib.util.find_spec("transformers") is not None:
        cls = make_ms_swift_callback_class(bridge, optimizer=optimizer)
        inst = cls()
        assert hasattr(inst, "on_log") and hasattr(inst, "on_evaluate")
        assert hasattr(inst, "on_step_end")
        assert inst.adapter.bridge is bridge

        registry_artifacts = tmp_path / "registry"

        def _registry_experiment(agent):
            return (
                Experiment("swift-registry-resume")
                .artifacts(registry_artifacts)
                .optimizer("adamw", learning_rate=2e-4)
                .goal(primary_metric="loss", direction="min", max_steps=3)
                .interventions(InterventionPolicy.learning_rate(max_calls=2, cooldown_steps=0))
                .agent(agent)
            )

        source_agent = AdaptiveLRAgent(patience=3, reduce_factor=0.5, min_delta=0.0, window=3)
        source_bridge = _registry_experiment(source_agent).bridge()
        source_callback = make_ms_swift_callback_class(source_bridge, optimizer=optimizer)()
        control = SimpleNamespace(should_training_stop=False, should_epoch_stop=False)
        source_callback.on_train_begin(None, SimpleNamespace(global_step=0), control)
        for step, loss in ((1, 1.0), (2, 0.8)):
            source_callback.on_log(None, SimpleNamespace(global_step=step, epoch=float(step)), control,
                                   logs={"loss": loss}, optimizer=optimizer)
        source_callback.on_save(None, SimpleNamespace(global_step=2), control)
        assert source_bridge.checkpoint_manager.load_step(2) is not None

        resumed_agent = AdaptiveLRAgent(patience=3, reduce_factor=0.5, min_delta=0.0, window=3)
        resumed_bridge = _registry_experiment(resumed_agent).bridge()
        resumed_callback = make_ms_swift_callback_class(resumed_bridge, optimizer=optimizer)()
        resumed_callback.on_train_begin(None, SimpleNamespace(global_step=2), control)
        assert resumed_bridge.state.step == 2
        assert resumed_agent.checkpoint_state() == source_agent.checkpoint_state()
        assert resumed_bridge.intervention_tracker.to_dict() == source_bridge.intervention_tracker.to_dict()
