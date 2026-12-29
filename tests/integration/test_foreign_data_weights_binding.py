from __future__ import annotations

from collections.abc import Mapping
from math import isclose

from wetrain import (
    AgentDecision,
    BaseAgent,
    DataWeightsBinding,
    Experiment,
    InterventionPolicy,
    InterventionRule,
)
from wetrain.testing import BackendTrainingEvidence, assert_backend_update_contract


class _ShiftToHardSourceAgent(BaseAgent):
    name = "shift-to-hard-source"

    def decide(self, graph, state):
        if state.step == 1:
            return AgentDecision(
                "adjust_data_weights",
                "focus the next native update on the hard source",
                {"data_weights": {"easy": 0.0, "hard": 1.0}},
            )
        return None

    def apply(self, graph, mutations, decision):
        mutations.set_data_weights(decision.payload["data_weights"])


def _experiment(artifact_dir, *, with_agent: bool = False) -> Experiment:
    experiment = (
        Experiment("foreign-data-weights")
        .artifacts(artifact_dir)
        .optimizer("sgd", learning_rate=0.1)
        .goal(primary_metric="loss", direction="min", max_steps=2)
        .interventions(
            InterventionPolicy(
                {
                    "adjust_data_weights": InterventionRule(max_calls=1, cooldown_steps=0),
                }
            )
        )
    )
    if with_agent:
        experiment.agent(_ShiftToHardSourceAgent())
    return experiment


def _run_weighted_sources(tmp_path, *, mode: str) -> BackendTrainingEvidence:
    native = {"weights": {"easy": 1.0, "hard": 0.0}}

    def read_weights():
        return native["weights"]

    def write_weights(value: dict[str, float]) -> None:
        native["weights"] = dict(value)

    binding = DataWeightsBinding(read_weights, write_weights, "toy_sampler.source_weights")
    adapter = None
    if mode in {"observe_only", "agent_controlled"}:
        adapter = _experiment(tmp_path / mode, with_agent=mode == "agent_controlled").foreign_adapter(
            control_bindings={"adjust_data_weights": binding}
        )

    parameter = 0.0
    losses: list[float] = []
    consumed: list[dict[str, float]] = []
    source_targets = {"easy": 1.0, "hard": 3.0}
    for step in (1, 2):
        weights = dict(native["weights"])
        consumed.append(weights)
        loss = sum(weights[source] * 0.5 * (parameter - target) ** 2
                   for source, target in source_targets.items())
        gradient = sum(weights[source] * (parameter - target)
                       for source, target in source_targets.items())
        parameter -= 0.1 * gradient
        losses.append(loss)

        if mode == "native_reference" and step == 1:
            native["weights"] = {"easy": 0.0, "hard": 1.0}
        if adapter is not None:
            adapter.report_step(
                {"loss": loss},
                step=step,
                learning_rate=0.1,
                run_agents=mode == "agent_controlled",
                save_checkpoint=False,
            )

    if adapter is not None:
        profile = adapter.capabilities().for_action("adjust_data_weights")
        assert profile.supported
        assert profile.target == "toy_sampler.source_weights"
        assert profile.verification == "readback"
        assert profile.write_point == "first_native_sampler_draw_after_write_prefetch_dependent"
        adapter.finish()

    return BackendTrainingEvidence(
        model_state={"parameter": parameter},
        optimizer_state={"learning_rate": 0.1},
        trajectory=losses,
        updates=len(losses),
        controls={"adjust_data_weights": consumed},
    )


def _equal(left, right) -> bool:
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        return left.keys() == right.keys() and all(_equal(left[key], right[key]) for key in left)
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        return len(left) == len(right) and all(_equal(a, b) for a, b in zip(left, right, strict=True))
    if isinstance(left, float) and isinstance(right, float):
        return isclose(left, right, rel_tol=1e-8, abs_tol=1e-10)
    return left == right


def test_agent_weight_binding_changes_the_next_native_update_with_native_equivalence(tmp_path):
    probe_native = {"weights": {"easy": 1.0, "hard": 0.0}}
    probe = _experiment(tmp_path / "probe").foreign_adapter(
        control_bindings={
            "adjust_data_weights": DataWeightsBinding(
                lambda: probe_native["weights"],
                lambda value: probe_native.update(weights=value),
                "toy_sampler.source_weights",
            )
        }
    )
    capabilities = probe.capabilities()
    probe.finish(status="stopped")

    assert_backend_update_contract(
        capabilities,
        action="adjust_data_weights",
        expected_control=[{"easy": 1.0, "hard": 0.0}, {"easy": 0.0, "hard": 1.0}],
        native_baseline=lambda: _run_weighted_sources(tmp_path, mode="native_baseline"),
        observe_only=lambda: _run_weighted_sources(tmp_path, mode="observe_only"),
        native_reference=lambda: _run_weighted_sources(tmp_path, mode="native_reference"),
        agent_controlled=lambda: _run_weighted_sources(tmp_path, mode="agent_controlled"),
        values_equal=_equal,
    )


def test_sidecar_restore_replays_external_data_weights(tmp_path):
    native = {"weights": {"easy": 1.0, "hard": 0.0}}

    def binding() -> DataWeightsBinding:
        return DataWeightsBinding(
            lambda: native["weights"],
            lambda value: native.update(weights=dict(value)),
            "toy_sampler.source_weights",
        )

    source = _experiment(tmp_path, with_agent=True).foreign_adapter(
        control_bindings={"adjust_data_weights": binding()},
        apply_learning_rate=False,
    )
    source.report_step({"loss": 2.0}, step=1)
    assert native["weights"] == {"easy": 0.0, "hard": 1.0}
    source.finish(status="stopped")

    # The native checkpoint predates the callback's post-update control write.
    native["weights"] = {"easy": 1.0, "hard": 0.0}
    resumed = _experiment(tmp_path).foreign_adapter(
        control_bindings={"adjust_data_weights": binding()},
        apply_learning_rate=False,
    )
    resumed.restore_checkpoint(step=1)
    restored = resumed.restore_native_controls()

    assert native["weights"] == {"easy": 0.0, "hard": 1.0}
    assert [(item.action, item.value, item.target) for item in restored] == [
        ("adjust_data_weights", {"easy": 0.0, "hard": 1.0}, "toy_sampler.source_weights")
    ]
    resumed.finish(status="stopped")


def test_data_weight_readback_failure_prevents_checkpoint_publication(tmp_path, monkeypatch):
    native = {"weights": {"easy": 1.0, "hard": 0.0}}
    adapter = _experiment(tmp_path, with_agent=True).foreign_adapter(
        control_bindings={
            "adjust_data_weights": DataWeightsBinding(
                lambda: native["weights"],
                lambda _value: None,
                "toy_sampler.source_weights",
            )
        }
    )
    published: list[bool] = []
    monkeypatch.setattr(adapter.bridge, "save_checkpoint", lambda: published.append(True))

    try:
        adapter.report_step({"loss": 2.0}, step=1)
    except RuntimeError as exc:
        assert "readback does not match" in str(exc)
    else:
        raise AssertionError("a failed data-weight write must stop the foreign run")

    assert not published
    assert adapter.bridge.state.diagnostics["mutation_recovery_required"]
    assert adapter.bridge.state.status == "failed"
    adapter.finish()
