"""Framework scalars should lead to the same local, distributed and replay decisions."""

from __future__ import annotations

from decimal import Decimal
from math import isnan
from pathlib import Path
from types import SimpleNamespace

import pytest

from wetrain import Experiment
from wetrain.governance import (
    DistributedPreCommitBarrier,
    FlightRecorder,
    FlightReplayer,
    PreCommitGate,
    PreCommitGatePolicy,
    SingleProcessBackend,
    aggregate_rank_metrics,
)
from wetrain.integrations import build_pytrio_adapter, build_trl_callback, build_verl_adapter
from wetrain.integrations.verl import normalize_verl_metrics


@pytest.fixture(params=["numpy", "torch"])
def array(request):
    lib = pytest.importorskip(request.param)
    return lib.asarray if request.param == "numpy" else lib.tensor


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_scalars_survive_recording_and_replay(array, bad: float, tmp_path: Path) -> None:
    policy = PreCommitGatePolicy(max_grad_norm=6.0)
    metrics = {"grad_norm": array(bad), "loss": array(1.25), "flag": array(True), "vector": array([1.0])}
    decision = PreCommitGate(policy).evaluate(step=1, metrics=metrics)
    assert not decision.commit and decision.triggers == ["non_finite:grad_norm"]
    path = tmp_path / "scalar.wtflight.jsonl"
    FlightRecorder(path).record(step=1, learning_rate=0.01, metrics=metrics, decision=decision)
    (record,) = FlightRecorder.load(path)
    assert set(record.metrics) == {"grad_norm", "loss"}
    assert record.metrics["loss"] == 1.25
    assert record.metrics["grad_norm"] == pytest.approx(bad, nan_ok=True)
    report = FlightReplayer().replay(path, candidate_policy=policy)
    assert report.original_first_reject_step == report.candidate_first_reject_step == 1


def test_loss_ema_and_thresholds_use_scalars_only(array) -> None:
    gate = PreCommitGate(PreCommitGatePolicy.for_rlvr(max_kl=0.1, max_grad_norm=0.5))
    assert gate.evaluate(step=1, metrics={"kl": array(True), "grad_norm": array([9])}).commit
    assert not gate.evaluate(step=2, metrics={"kl": array(0.2)}).commit
    gate = PreCommitGate(PreCommitGatePolicy(max_loss_ratio=2.0))
    assert gate.evaluate(step=1, metrics={"loss": array(1)}).commit
    assert gate.evaluate(step=2, metrics={"loss": array(3)}).triggers == ["loss_spike:3.0000>2.0000"]
    assert gate.stats()["healthy_loss_ema"] == 1.0


def test_distributed_scalars_converted_before_gather(array) -> None:
    class InspectGather(SingleProcessBackend):
        def all_gather_objects(self, obj):
            assert obj == {"loss": 1.5}
            assert type(obj["loss"]) is float
            return [obj]

    gate = PreCommitGate()
    barrier = DistributedPreCommitBarrier(gate, backend=InspectGather())
    barrier.evaluate_synchronized(step=1, local_metrics={"loss": array(1.5), "mask": array([True])})
    ranks = [{"loss": array(2), "reward": array(4)}, {"loss": array(float("nan")), "reward": array(6)}]
    agg, bad, failing = aggregate_rank_metrics(ranks)
    assert bad and failing == [1] and isnan(agg["loss"]) and agg["reward"] == 5.0
    decisions = barrier.evaluate_group_offline(gate, step=2, per_rank_metrics=ranks)
    assert all(not d.commit and d.failing_ranks == [1] for d in decisions)


def test_rl_adapter_inputs_reach_gate_but_reporting_stays_finite(array) -> None:
    bridge = Experiment("scalars").goal(primary_metric="loss", direction="min", target=0.1, max_steps=5).bridge()
    bad = array(float("nan"))
    metrics = {"actor/grad_norm": bad, "actor/pg_loss": array(1.5)}
    verl = build_verl_adapter(bridge, pre_commit_gate=PreCommitGate())
    assert "non_finite:grad_norm" in verl.evaluate_pre_commit(metrics, step=1).triggers
    assert normalize_verl_metrics(metrics) == {"actor/pg_loss": 1.5, "loss": 1.5}
    trio = build_pytrio_adapter(bridge, pre_commit_gate=PreCommitGate())
    for source in ({"metrics": {"loss": bad}}, SimpleNamespace(loss=bad)):
        assert not trio.evaluate_pre_commit(source, step=1).commit
    callback = build_trl_callback(bridge, pre_commit_gate=PreCommitGate())
    callback.on_log(None, SimpleNamespace(global_step=1), None, logs={"loss": bad})
    assert callback.last_pre_commit is not None and not callback.last_pre_commit.commit


def test_numpy_scalar_nonfinite() -> None:
    np = pytest.importorskip("numpy")
    gate = PreCommitGate(PreCommitGatePolicy(max_grad_norm=6.0))
    decision = gate.evaluate(step=1, metrics={"grad_norm": np.float32("inf")})
    assert decision.triggers == ["non_finite:grad_norm"]


def test_python_threshold_compatibility() -> None:
    gate = PreCommitGate(PreCommitGatePolicy.for_rlvr(max_grad_norm=6.0, max_kl=0.1))
    decision = gate.evaluate(step=1, metrics={"kl": Decimal("NaN"), "grad_norm": "inf", "label": "train"})
    assert set(decision.triggers) == {"non_finite:kl", "non_finite:grad_norm"}
    assert not gate.evaluate(step=2, metrics={"grad_norm": "7.5"}).commit


def test_unreadable_scalar_does_not_abort_gather() -> None:
    class Unreadable:
        ndim = 0

        def item(self):
            raise RuntimeError("cannot read scalar")

    barrier = DistributedPreCommitBarrier(PreCommitGate())
    decision = barrier.evaluate_synchronized(step=1, local_metrics={"loss": Unreadable()})
    assert not decision.commit and decision.failing_ranks == [0]


def test_scalar_is_read_once_without_framework_imports() -> None:
    class Scalar:
        ndim = 0
        calls = 0

        def item(self):
            self.calls += 1
            return 3.0

    scalar = Scalar()
    gate = PreCommitGate(PreCommitGatePolicy(max_grad_norm=1.0))
    assert not gate.evaluate(step=1, metrics={"grad_norm": scalar}).commit
    assert scalar.calls == 1
    assert gate.evaluate(step=2, metrics={"grad_norm": True}).commit
    permissive = PreCommitGate(PreCommitGatePolicy(reject_non_finite=False))
    assert permissive.evaluate(step=1, metrics={"loss": float("nan")}).commit
    assert permissive.stats()["healthy_loss_ema"] is None
