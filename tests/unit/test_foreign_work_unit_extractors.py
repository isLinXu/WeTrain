from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace

import pytest

from wetrain import Experiment, ForeignStepContext, WorkUnit
from wetrain.integrations._work_units import (
    aggregate_work_unit_declarations,
    extract_work_unit_data,
    normalize_work_unit_declaration,
)
from wetrain.integrations.foreign import ForeignTrainerAdapter
from wetrain.integrations.hf_trainer import HFTrainerWeTrainCallback
from wetrain.integrations.lightning import _LightningWeTrainCallbackCore, build_lightning_callback
from wetrain.integrations.yolo import YOLOWeTrainCallbacks


def _bridge(name: str = "work-unit-callback"):
    return (
        Experiment(name)
        .optimizer("sgd", learning_rate=0.01)
        .goal(primary_metric="loss", direction="min", max_steps=10)
        .bridge()
    )


def test_shared_extractor_context_is_framework_neutral_and_validates_work() -> None:
    seen: list[ForeignStepContext] = []

    def extractor(context: ForeignStepContext) -> WorkUnit:
        seen.append(context)
        return WorkUnit(count=128, name=" tokens ")

    data = extract_work_unit_data(
        extractor,
        framework="unit-test",
        step=3,
        epoch=2,
        metrics={"loss": 0.5},
        native_event={"batch": object()},
    )

    assert data == {"work_units": 128.0, "work_unit_name": "tokens"}
    assert seen[0].phase == "training"
    assert seen[0].step == 3
    assert seen[0].metrics["loss"] == 0.5
    with pytest.raises(TypeError):
        seen[0].metrics["loss"] = 9.0  # type: ignore[index]


@pytest.mark.parametrize(
    "work,match",
    [
        (WorkUnit(count=True, name="samples"), "count"),
        (WorkUnit(count=0, name="samples"), "count"),
        (WorkUnit(count=float("inf"), name="samples"), "count"),
        pytest.param(WorkUnit(count=10**10000, name="samples"), "count", id="integer-overflow"),
        (WorkUnit(count=1, name="  "), "name"),
        (WorkUnit(count=1, name="samples", scope="worker"), "scope"),
        ({"work_units": 1, "work_unit_name": "samples"}, "WorkUnit or None"),
    ],
)
def test_shared_extractor_rejects_invalid_values(work: object, match: str) -> None:
    with pytest.raises((TypeError, ValueError), match=match):
        extract_work_unit_data(
            lambda _context: work,  # type: ignore[arg-type]
            framework="unit-test",
            step=1,
            epoch=None,
            metrics={"loss": 1.0},
            native_event={},
        )


def test_rank_local_work_units_sum_to_global_while_global_declarations_are_not_summed() -> None:
    local = [
        normalize_work_unit_declaration(
            {"work_units": count, "work_unit_name": "tokens", "work_unit_scope": "rank_local"}
        )
        for count in (0, 7, 16)
    ]
    global_counts = [
        normalize_work_unit_declaration(
            {"work_units": 23, "work_unit_name": "tokens", "work_unit_scope": "global"}
        )
        for _ in range(3)
    ]

    assert aggregate_work_unit_declarations(local) == {
        "work_units": 23.0,
        "work_unit_name": "tokens",
        "work_unit_scope": "global",
    }
    assert aggregate_work_unit_declarations(global_counts)["work_units"] == 23.0


@pytest.mark.parametrize(
    "declarations,match",
    [
        ([None, {"count": 2.0, "name": "samples", "scope": "global"}], "all distributed ranks"),
        ([{"count": 2.0, "name": "samples", "scope": "global"},
          {"count": 3.0, "name": "samples", "scope": "global"}], "global work-unit counts"),
        ([{"count": 2.0, "name": "tokens", "scope": "rank_local"},
          {"count": 3.0, "name": "samples", "scope": "rank_local"}], "names must match"),
        ([{"count": 0.0, "name": "samples", "scope": "rank_local"}], "finite and positive"),
        ([{"count": 4.0, "name": "samples", "scope": None},
          {"count": 4.0, "name": "samples", "scope": None}], "scope must be explicit"),
    ],
)
def test_work_unit_aggregation_rejects_incomplete_or_inconsistent_rank_evidence(declarations, match) -> None:
    with pytest.raises(ValueError, match=match):
        aggregate_work_unit_declarations(declarations)


def test_distributed_work_units_require_collective_sync(monkeypatch) -> None:
    monkeypatch.setattr(ForeignTrainerAdapter, "_dist_info", staticmethod(lambda: (True, 0, object())))
    adapter = ForeignTrainerAdapter(_bridge("work-unit-sync-required"), distributed_sync=False)

    with pytest.raises(RuntimeError, match="requires distributed_sync=True"):
        adapter.report_step(
            {"loss": 1.0},
            step=1,
            save_checkpoint=False,
            data={"work_units": 8, "work_unit_name": "tokens"},
        )
    assert adapter.bridge.state.step == 0
    assert adapter.bridge.state.status == "failed"


def test_hf_extractor_runs_once_per_training_step_and_skips_evaluation() -> None:
    seen: list[int] = []

    def extractor(context: ForeignStepContext) -> WorkUnit:
        seen.append(context.step)
        return WorkUnit(count=64, name="tokens", scope="rank_local")

    callback = HFTrainerWeTrainCallback(
        ForeignTrainerAdapter(_bridge("hf-work-units")),
        work_unit_extractor=extractor,
    )
    control = SimpleNamespace(should_training_stop=False)
    callback.on_train_begin(None, SimpleNamespace(global_step=0), control)

    state = SimpleNamespace(global_step=1, epoch=0.1)
    callback.on_log(None, state, control, logs={"loss": 0.5})
    callback.on_log(None, state, control, logs={"loss": 0.4})
    callback.on_log(None, state, control, logs={"eval_loss": 0.3})

    assert seen == [1]
    assert callback.adapter.bridge.state.history["data.work_units"] == [(1, 64.0)]
    assert callback.adapter.bridge.state.categorical_history["data.work_unit_name"] == [(1, "tokens")]
    assert callback.adapter.bridge.state.categorical_history["data.work_unit_scope"] == [(1, "global")]


def test_work_unit_extractor_failure_reaches_collective_preflight(monkeypatch) -> None:
    class TwoRankCollective:
        phases: list[str] = []
        rank = 0
        world_size = 2

        def all_gather_object(self, report: dict[str, object]) -> list[object]:
            signature = report["signature"]
            phase = signature[-1]  # type: ignore[index]
            self.phases.append(phase)  # type: ignore[arg-type]
            reports: list[object] = [dict(report, rank=rank) for rank in range(self.world_size)]
            if phase == "observe":
                reports[1] = {
                    "signature": signature,
                    "rank": 1,
                    "world_size": self.world_size,
                    "error": "RuntimeError: injected rank-local failure",
                }
            return reports

        @staticmethod
        def broadcast_object(value: object, *, src: int = 0) -> object:
            return value

    collective = TwoRankCollective()
    monkeypatch.setattr(
        ForeignTrainerAdapter,
        "_dist_info",
        staticmethod(lambda: (True, 0, collective)),
    )
    callback = HFTrainerWeTrainCallback(
        ForeignTrainerAdapter(_bridge("hf-work-unit-failure")),
        work_unit_extractor=lambda _context: WorkUnit(count=0, name="tokens"),
    )
    with pytest.raises(RuntimeError, match="Foreign observe failed"):
        callback.on_log(
            None,
            SimpleNamespace(global_step=1, epoch=0.1),
            SimpleNamespace(should_training_stop=False),
            logs={"loss": 0.5},
        )

    assert collective.phases == ["native-control-read", "observe"]
    assert callback.adapter.bridge.state.step == 0
    assert callback.adapter.bridge.state.status == "failed"


def test_lightning_extractor_receives_native_update_event() -> None:
    captured: list[ForeignStepContext] = []

    def extractor(context: ForeignStepContext) -> WorkUnit:
        captured.append(context)
        return WorkUnit(count=len(context.native_event["batch"]["tokens"]), name="samples")

    adapter = ForeignTrainerAdapter(_bridge("lightning-work-units"))
    callback = _LightningWeTrainCallbackCore(adapter, work_unit_extractor=extractor)
    trainer = SimpleNamespace(global_step=1, current_epoch=2, optimizers=[])
    batch = {"tokens": [1, 2, 3]}
    callback.on_train_batch_end(trainer, object(), {"loss": 0.5}, batch, 4)

    assert adapter.bridge.state.data["work_units"] == 3.0
    assert captured[0].framework == "pytorch-lightning"
    assert captured[0].native_event["batch_idx"] == 4
    assert captured[0].native_event["batch"] is batch


def test_lightning_builder_forwards_work_unit_extractor_without_runtime_dependency(monkeypatch) -> None:
    lightning = ModuleType("pytorch_lightning")
    lightning.__path__ = []  # type: ignore[attr-defined]
    callbacks = ModuleType("pytorch_lightning.callbacks")

    class Callback:
        pass

    callbacks.Callback = Callback  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "pytorch_lightning", lightning)
    monkeypatch.setitem(sys.modules, "pytorch_lightning.callbacks", callbacks)

    adapter = ForeignTrainerAdapter(_bridge("lightning-builder-work-units"))
    callback = build_lightning_callback(
        adapter,
        work_unit_extractor=lambda _context: WorkUnit(count=9, name="samples"),
    )
    trainer = SimpleNamespace(
        global_step=1,
        current_epoch=0,
        optimizers=[SimpleNamespace(param_groups=[{"lr": 0.01}])],
    )
    callback.on_train_batch_end(trainer, object(), {"loss": 0.5}, [1] * 9, 0)

    assert adapter.bridge.state.history["data.work_units"] == [(1, 9.0)]


def test_yolo_extractor_only_runs_at_a_fresh_epoch_boundary() -> None:
    seen: list[int] = []

    def extractor(context: ForeignStepContext) -> WorkUnit:
        seen.append(context.epoch or 0)
        return WorkUnit(count=context.native_event["trainer"].samples_seen, name="samples")

    adapter = ForeignTrainerAdapter(_bridge("yolo-work-units"))
    callback = YOLOWeTrainCallbacks(adapter, work_unit_extractor=extractor)
    trainer = SimpleNamespace(
        epoch=0,
        samples_seen=24,
        metrics={"loss": 0.5},
        optimizer=SimpleNamespace(param_groups=[{"lr": 0.01}]),
        stop_training=False,
    )

    callback.on_train_epoch_end(trainer)
    callback.on_fit_epoch_end(trainer)

    assert seen == [0]
    assert adapter.bridge.state.history["data.work_units"] == [(1, 24.0)]
    assert adapter.bridge.state.categorical_history["data.work_unit_name"] == [(1, "samples")]
