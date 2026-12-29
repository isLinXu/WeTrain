from __future__ import annotations

import json

import pytest

from wetrain import Experiment, GenericTrainingBridge
from wetrain.integrations import ForeignTrainerAdapter
from wetrain.memory.checkpoint import CheckpointManager


class _BrokenIndex:
    def __index__(self) -> int:
        raise RuntimeError("broken integer index")


def _bridge(name: str = "step-contract") -> GenericTrainingBridge:
    return Experiment(name).goal(primary_metric="loss", direction="min", max_steps=5).bridge()


@pytest.mark.parametrize("step", [True, False, 1.5, "1", -1, -10])
def test_bridge_rejects_invalid_observation_steps_before_starting(step: object) -> None:
    bridge = _bridge()
    timeline_id = bridge.state.timeline_id

    with pytest.raises((TypeError, ValueError)):
        bridge.observe_step(step=step, metrics={"loss": 1.0}, save_checkpoint=False)  # type: ignore[arg-type]

    assert bridge.state.step == 0
    assert bridge.state.status == "initialized"
    assert bridge.state.timeline_id == timeline_id
    assert len(bridge.event_log.events) == 0


@pytest.mark.parametrize("step", [True, 1.5, -1])
def test_bridge_rejects_invalid_error_steps_before_recording_error(step: object) -> None:
    bridge = _bridge("invalid-error-step")

    with pytest.raises((TypeError, ValueError)):
        bridge.observe_error(RuntimeError("native failure"), step=step)  # type: ignore[arg-type]

    assert bridge.state.step == 0
    assert bridge.state.status == "initialized"
    assert len(bridge.event_log.events) == 0


def test_bridge_preserves_valid_rewind_as_a_new_timeline() -> None:
    bridge = _bridge("valid-step-rewind")
    bridge.observe_step(step=3, metrics={"loss": 1.0}, save_checkpoint=False)
    previous_timeline = bridge.state.timeline_id

    bridge.observe_step(step=1, metrics={"loss": 0.9}, save_checkpoint=False)

    assert bridge.state.step == 1
    assert bridge.state.timeline_id != previous_timeline


@pytest.mark.parametrize("step", [True, 1.5, "1", -1, _BrokenIndex()])
def test_foreign_adapter_latches_invalid_native_step_boundary(step: object) -> None:
    bridge = _bridge("foreign-invalid-step")
    adapter = ForeignTrainerAdapter(bridge, distributed_sync=False)

    with pytest.raises(RuntimeError, match="Foreign native-control-read failed"):
        adapter.report_step({"loss": 1.0}, step=step, save_checkpoint=False)  # type: ignore[arg-type]

    assert bridge.state.step == 0
    assert bridge.state.status == "failed"
    assert bridge.state.diagnostics["mutation_recovery_required"] is True


@pytest.mark.parametrize("operation", ["publish", "restore"])
@pytest.mark.parametrize("step", [True, 1.5, "1", -1])
def test_foreign_adapter_latches_invalid_checkpoint_step(operation: str, step: object) -> None:
    adapter = ForeignTrainerAdapter(_bridge("foreign-invalid-checkpoint-step"), distributed_sync=False)

    with pytest.raises(RuntimeError, match="Foreign checkpoint-.* failed"):
        if operation == "publish":
            adapter.publish_checkpoint(step=step)  # type: ignore[arg-type]
        else:
            adapter.restore_checkpoint(step=step)  # type: ignore[arg-type]

    assert adapter.bridge.state.status == "failed"
    assert adapter.bridge.state.diagnostics["mutation_recovery_required"] is True


@pytest.mark.parametrize("step", [True, 1.5, "1", -1])
def test_checkpoint_manager_rejects_invalid_steps_before_publishing(tmp_path, step: object) -> None:
    manager = CheckpointManager(tmp_path)

    with pytest.raises((TypeError, ValueError)):
        manager.save(step, {"step": step, "state": {"step": step}})  # type: ignore[arg-type]

    assert manager.list_steps() == []
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("field", ["step", "state"])
def test_checkpoint_manager_rejects_boolean_payload_step_identity(tmp_path, field: str) -> None:
    manager = CheckpointManager(tmp_path)
    payload = {"step": 1, "state": {"step": 1}}
    if field == "step":
        payload["step"] = True
    else:
        payload["state"]["step"] = True

    with pytest.raises(TypeError, match="not bool"):
        manager.save_with_weights(1, payload, b"weights")

    assert manager.list_steps() == []
    assert list(tmp_path.iterdir()) == []


def test_checkpoint_manager_ignores_legacy_negative_step_filename(tmp_path) -> None:
    manager = CheckpointManager(tmp_path)
    (tmp_path / "step--0001.json").write_text(
        json.dumps({"step": -1, "state": {"step": -1}}),
        encoding="utf-8",
    )
    manager.save(2, {"step": 2, "state": {"step": 2}})

    assert manager.list_steps() == [2]
    assert manager.load_latest() == {"step": 2, "state": {"step": 2}}


@pytest.mark.parametrize("operation", ["save", "save_weights", "load", "delete", "delete_weights"])
def test_checkpoint_step_specific_operations_reject_negative_step(tmp_path, operation: str) -> None:
    manager = CheckpointManager(tmp_path)
    with pytest.raises(ValueError, match="non-negative integer"):
        if operation == "save":
            manager.save(-1, {})
        elif operation == "save_weights":
            manager.save_weights_bytes(-1, b"weights")
        elif operation == "load":
            manager.load_step(-1)
        elif operation == "delete":
            manager.delete_step(-1)
        else:
            manager.delete_weights(-1)

    assert list(tmp_path.iterdir()) == []
