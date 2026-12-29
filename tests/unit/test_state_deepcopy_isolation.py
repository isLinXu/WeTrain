"""Tests verifying fast TrainingState/TypedLayer __deepcopy__ preserves full isolation."""

from __future__ import annotations

from copy import deepcopy

from wetrain.core.state import StateHistoryConfig, TrainingState


def test_training_state_deepcopy_isolates_layers_nested_dicts_and_history() -> None:
    st = TrainingState(
        step=5,
        epoch=1,
        status="running",
        learning_rate=1e-3,
        best_metric=0.42,
        goal_progress=0.5,
        history_config=StateHistoryConfig(enabled=True, layers={"metrics", "data"}, max_points=100),
    )
    st.metrics["loss"] = 0.5
    st.diagnostics["nested"] = {"items": [1, 2, 3]}
    st.data["work_unit_name"] = "tokens"
    st.updated_metrics = frozenset({"loss"})
    st.record_history(step=5)

    cloned = deepcopy(st)

    # Scalar & provenance fidelity
    assert cloned.step == 5
    assert cloned.timeline_id == st.timeline_id
    assert cloned.updated_metrics == frozenset({"loss"})
    assert cloned.query("loss") == 0.5
    assert cloned.metrics.strict == st.metrics.strict

    # Mutate cloned layers, nested containers, history lists, and config
    cloned.metrics["loss"] = 999.0
    cloned.diagnostics["nested"]["items"].append(4)
    cloned.history["loss"].append((6, 0.1))
    cloned.categorical_history["data.work_unit_name"].append((6, "samples"))
    cloned.history_config.enabled = False

    # Original state must remain completely untouched
    assert st.metrics["loss"] == 0.5
    assert st.diagnostics["nested"]["items"] == [1, 2, 3]
    assert st.history["loss"] == [(5, 0.5)]
    assert st.categorical_history["data.work_unit_name"] == [(5, "tokens")]
    assert st.history_config.enabled is True
