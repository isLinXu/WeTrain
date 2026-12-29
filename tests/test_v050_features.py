"""Tests for v0.5.0 features: Storage-backed persistence, resumption, event streaming, distributed aggregation."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from wetrain.core.event_stream import (
    CallbackSubscriber,
    EventStream,
    QueueSubscriber,
)
from wetrain.core.events import Event, EventLog
from wetrain.core.experiment import Experiment
from wetrain.memory import MemoryRecord
from wetrain.memory.checkpoint import (
    CheckpointManager,
    ResumeConfig,
    build_checkpoint_manager,
    build_memory_storage,
)
from wetrain.memory.storage import InMemoryStorageBackend, StorageConfig

# ════════════════════════════════════════════════════════════════════
# P0: Storage-backed CheckpointManager
# ════════════════════════════════════════════════════════════════════


class TestCheckpointManagerWithStorage:
    def test_save_and_load_via_storage_backend(self, tmp_path: Path):
        storage = InMemoryStorageBackend()
        mgr = CheckpointManager(directory=tmp_path / "ckpts", storage=storage)
        mgr.save(10, {"step": 10, "loss": 0.5})
        mgr.save(20, {"step": 20, "loss": 0.3})

        data = mgr.load_step(10)
        assert data is not None
        assert data["step"] == 10
        assert data["loss"] == 0.5

        latest = mgr.load_latest()
        assert latest is not None
        assert latest["step"] == 20

    def test_list_steps_via_storage(self, tmp_path: Path):
        storage = InMemoryStorageBackend()
        mgr = CheckpointManager(directory=tmp_path / "ckpts", storage=storage)
        mgr.save(5, {"step": 5})
        mgr.save(15, {"step": 15})
        mgr.save(10, {"step": 10})

        steps = mgr.list_steps()
        assert steps == [5, 10, 15]

    def test_delete_step_via_storage(self, tmp_path: Path):
        storage = InMemoryStorageBackend()
        mgr = CheckpointManager(directory=tmp_path / "ckpts", storage=storage)
        mgr.save(5, {"step": 5})
        mgr.save(10, {"step": 10})

        assert mgr.delete_step(5) is True
        assert mgr.load_step(5) is None
        assert mgr.load_step(10) is not None

    def test_prune_keep_last_via_storage(self, tmp_path: Path):
        storage = InMemoryStorageBackend()
        mgr = CheckpointManager(directory=tmp_path / "ckpts", storage=storage)
        mgr.save(5, {"step": 5})
        mgr.save_weights_bytes(5, b"w5")
        mgr.save(10, {"step": 10})
        mgr.save_weights_bytes(10, b"w10")
        mgr.save(15, {"step": 15})
        mgr.save_weights_bytes(15, b"w15")

        deleted = mgr.prune_keep_last(2)
        assert deleted == [5]
        assert mgr.list_steps() == [10, 15]
        assert mgr.load_weights_bytes(5) is None
        assert mgr.load_weights_bytes(10) == b"w10"
        assert mgr.load_weights_bytes(15) == b"w15"

    def test_local_fallback_still_works(self, tmp_path: Path):
        mgr = CheckpointManager(directory=tmp_path / "ckpts")
        mgr.save(10, {"step": 10, "loss": 0.5})

        data = mgr.load_step(10)
        assert data is not None
        assert data["step"] == 10

    def test_build_checkpoint_manager_with_storage(self, tmp_path: Path):
        storage = InMemoryStorageBackend()
        mgr = build_checkpoint_manager(tmp_path / "ckpts", storage=storage)
        assert mgr.storage is storage

    def test_build_checkpoint_manager_without_storage(self, tmp_path: Path):
        mgr = build_checkpoint_manager(tmp_path / "ckpts")
        assert mgr.storage is None


# ════════════════════════════════════════════════════════════════════
# P0: Storage-backed ExperimentMemory
# ════════════════════════════════════════════════════════════════════


class TestStorageAwareExperimentMemory:
    def test_append_and_records(self):
        storage = InMemoryStorageBackend()
        mem = build_memory_storage("memory/test", storage=storage)
        record = MemoryRecord(
            experiment="test-exp",
            step=1,
            metrics={"loss": 0.5},
            optimization={},
            representation={},
            runtime={},
            data={},
            diagnostics={},
            graph={},
        )
        mem.append(record)
        recs = mem.records()
        assert len(recs) == 1
        assert recs[0]["experiment"] == "test-exp"
        assert recs[0]["metrics"]["loss"] == 0.5

    def test_search_and_best(self):
        storage = InMemoryStorageBackend()
        mem = build_memory_storage("memory/test", storage=storage)
        for i in range(5):
            mem.append(
                MemoryRecord(
                    experiment="test-exp",
                    step=i,
                    metrics={"loss": 1.0 / (i + 1)},
                    optimization={},
                    representation={},
                    runtime={},
                    data={},
                    diagnostics={},
                    graph={},
                )
            )
        best = mem.best("loss", direction="min")
        assert best is not None
        assert best["metrics"]["loss"] == pytest.approx(0.2)

    def test_local_fallback_returns_experiment_memory(self, tmp_path: Path):
        mem = build_memory_storage(tmp_path / "records.jsonl")
        from wetrain.memory import ExperimentMemory
        assert isinstance(mem, ExperimentMemory)


# ════════════════════════════════════════════════════════════════════
# P0: Training Resumption
# ════════════════════════════════════════════════════════════════════


class TestResumeConfig:
    def test_resume_from_latest(self, tmp_path: Path):
        mgr = CheckpointManager(directory=tmp_path / "ckpts")
        mgr.save(10, {"step": 10, "status": "running"})
        mgr.save(20, {"step": 20, "status": "running"})

        config = ResumeConfig(enabled=True)
        step = config.latest_step_from(mgr)
        assert step == 20

    def test_resume_from_specific_step(self, tmp_path: Path):
        mgr = CheckpointManager(directory=tmp_path / "ckpts")
        mgr.save(10, {"step": 10})
        mgr.save(20, {"step": 20})

        config = ResumeConfig(enabled=True, from_step=10)
        step = config.latest_step_from(mgr)
        assert step == 10

    def test_resume_disabled(self, tmp_path: Path):
        mgr = CheckpointManager(directory=tmp_path / "ckpts")
        mgr.save(10, {"step": 10})

        config = ResumeConfig(enabled=False)
        step = config.latest_step_from(mgr)
        assert step is None

    def test_resume_no_checkpoints(self, tmp_path: Path):
        mgr = CheckpointManager(directory=tmp_path / "ckpts")
        config = ResumeConfig(enabled=True)
        step = config.latest_step_from(mgr)
        assert step is None


class TestExperimentResume:
    def test_experiment_with_resume_config(self, tmp_path: Path):
        exp = (
            Experiment(name="test-resume")
            .model("linear", input_dim=10, output_dim=2)
            .optimizer("sgd", lr=0.01)
            .goal(primary_metric="loss", direction="min", max_steps=5)
            .resume(enabled=True, keep_checkpoints=2)
        )
        assert exp.resume_config is not None
        assert exp.resume_config.enabled is True
        assert exp.resume_config.keep_checkpoints == 2

    def test_experiment_with_storage_config(self, tmp_path: Path):
        exp = (
            Experiment(name="test-storage")
            .model("linear", input_dim=10, output_dim=2)
            .optimizer("sgd", lr=0.01)
            .goal(primary_metric="loss", direction="min", max_steps=5)
            .storage(StorageConfig(backend_type="in_memory"))
        )
        assert exp.storage_config is not None
        assert exp.storage_config.backend_type == "in_memory"


# ════════════════════════════════════════════════════════════════════
# P1: Event Streaming
# ════════════════════════════════════════════════════════════════════


class TestEventStream:
    def test_subscribe_and_publish(self):
        stream = EventStream()
        collector = QueueSubscriber()
        stream.subscribe(collector)
        stream.start()

        stream.publish(Event(kind="step_end", message="done", step=1))
        stream.publish(Event(kind="step_end", message="done", step=2))

        event = collector.get(timeout=1.0)
        assert event is not None
        assert event.step == 1

        stream.stop()

    def test_typed_subscriber_filters_kinds(self):
        stream = EventStream()
        collector = QueueSubscriber(kinds={"step_end"})
        stream.subscribe(collector)

        stream.publish(Event(kind="step_end", message="yes", step=1))
        stream.publish(Event(kind="agent_action", message="no", step=1))

        time.sleep(0.2)
        events = collector.collect(max_items=10)
        assert len(events) == 1
        assert events[0].kind == "step_end"

        stream.stop()

    def test_callback_subscriber(self):
        received: list[Event] = []
        subscriber = CallbackSubscriber(lambda e: received.append(e))
        stream = EventStream()
        stream.subscribe(subscriber)
        stream.start()

        stream.publish(Event(kind="test", message="hello", step=0))
        time.sleep(0.1)

        assert len(received) == 1
        assert received[0].message == "hello"

        stream.stop()

    def test_unsubscribe(self):
        stream = EventStream()
        collector = QueueSubscriber()
        stream.subscribe(collector)
        stream.start()

        stream.publish(Event(kind="test", message="before", step=0))
        time.sleep(0.05)

        stream.unsubscribe(collector)
        stream.publish(Event(kind="test", message="after", step=1))
        time.sleep(0.05)

        events = collector.collect(max_items=10)
        assert len(events) == 1
        assert events[0].message == "before"

        stream.stop()

    def test_stats(self):
        stream = EventStream()
        collector = QueueSubscriber()
        stream.subscribe(collector)
        stream.start()

        stream.publish(Event(kind="test", message="", step=0))
        stream.publish(Event(kind="test", message="", step=1))

        stats = stream.stats()
        assert stats["published_count"] == 2
        assert stats["subscriber_count"] == 1

        stream.stop()


class TestEventLogWithStream:
    def test_bind_stream_publishes_events(self):
        log = EventLog()
        stream = EventStream()
        collector = QueueSubscriber()
        stream.subscribe(collector)
        stream.start()
        log.bind_stream(stream)

        log.emit("step_end", "done", step=1, loss=0.5)

        event = collector.get(timeout=1.0)
        assert event is not None
        assert event.kind == "step_end"
        assert event.payload["loss"] == 0.5

        stream.stop()


# ════════════════════════════════════════════════════════════════════
# P1: Distributed Aggregation Enhancement
# ════════════════════════════════════════════════════════════════════


class TestDistributedAggregation:
    def test_aggregate_with_stddev_and_percentiles(self):
        from wetrain.torch.distributed import RankResult, _aggregate_metrics

        results = [
            RankResult(rank=0, status="done", state={"metrics": {"loss": 0.1, "acc": 0.9}}, graph={}, timeline=[], error=None),
            RankResult(rank=1, status="done", state={"metrics": {"loss": 0.3, "acc": 0.7}}, graph={}, timeline=[], error=None),
            RankResult(rank=2, status="done", state={"metrics": {"loss": 0.2, "acc": 0.8}}, graph={}, timeline=[], error=None),
        ]
        agg = _aggregate_metrics(results)
        assert "loss" in agg
        assert agg["loss"]["mean"] == pytest.approx(0.2)
        assert agg["loss"]["stddev"] > 0
        assert agg["loss"]["p50"] is not None
        assert agg["loss"]["p90"] is not None
        assert agg["loss"]["p99"] is not None

    def test_detect_divergences(self):
        from wetrain.torch.distributed import _detect_divergences

        aggregated = {
            "loss": {"mean": 0.1, "stddev": 0.5, "min": 0.0, "max": 1.0, "count": 4.0, "p50": 0.1, "p90": 0.9, "p99": 1.0},
            "acc": {"mean": 0.9, "stddev": 0.01, "min": 0.89, "max": 0.91, "count": 4.0, "p50": 0.9, "p90": 0.91, "p99": 0.91},
        }
        divergences = _detect_divergences(aggregated, threshold=1.0)
        # loss: stddev/mean = 0.5/0.1 = 5.0 > 1.0 => diverged
        # acc: stddev/mean = 0.01/0.9 ≈ 0.011 < 1.0 => ok
        assert len(divergences) == 1
        assert divergences[0].metric == "loss"

    def test_detect_no_divergences_when_disabled(self):
        from wetrain.torch.distributed import _detect_divergences

        aggregated = {"loss": {"mean": 0.1, "stddev": 0.5, "min": 0.0, "max": 1.0, "count": 4.0, "p50": 0.1, "p90": 0.9, "p99": 1.0}}
        divergences = _detect_divergences(aggregated, threshold=0.0)
        assert len(divergences) == 0

    def test_compute_histograms(self):
        from wetrain.torch.distributed import RankResult, _compute_histograms

        results = [
            RankResult(rank=0, status="done", state={"metrics": {"loss": 0.1}}, graph={}, timeline=[], error=None),
            RankResult(rank=1, status="done", state={"metrics": {"loss": 0.3}}, graph={}, timeline=[], error=None),
            RankResult(rank=2, status="done", state={"metrics": {"loss": 0.5}}, graph={}, timeline=[], error=None),
        ]
        hist = _compute_histograms(results, bins=2)
        assert "loss" in hist
        assert len(hist["loss"]) == 2
        total_count = sum(bucket["count"] for bucket in hist["loss"])
        assert total_count == 3

    def test_aggregation_config_defaults(self):
        from wetrain.torch.distributed import DistributedAggregationConfig

        config = DistributedAggregationConfig()
        assert config.divergence_threshold == 0.0
        assert config.include_per_rank is False
        assert config.histogram_bins == 0

    def test_metric_divergence_property(self):
        from wetrain.torch.distributed import MetricDivergence

        div = MetricDivergence(metric="loss", stddev=0.5, mean=0.1, ratio=5.0, threshold=1.0)
        assert div.diverged is True

        ok = MetricDivergence(metric="acc", stddev=0.01, mean=0.9, ratio=0.011, threshold=1.0)
        assert ok.diverged is False


# ════════════════════════════════════════════════════════════════════
# Integration: Full Experiment with new features
# ════════════════════════════════════════════════════════════════════


class TestIntegrationV050:
    def test_experiment_builder_chains_new_methods(self):
        exp = (
            Experiment(name="integration-test")
            .model("linear", input_dim=10, output_dim=2)
            .optimizer("sgd", lr=0.01)
            .goal(primary_metric="loss", direction="min", max_steps=3)
            .storage(StorageConfig(backend_type="in_memory"))
            .resume(enabled=True, keep_checkpoints=2)
        )
        assert exp.storage_config is not None
        assert exp.resume_config is not None

    def test_event_stream_bound_to_training(self):
        log = EventLog()
        stream = EventStream()
        collector = QueueSubscriber(kinds={"step_end"})
        stream.subscribe(collector)
        log.bind_stream(stream)

        for step in range(5):
            log.emit("step_end", f"step {step}", step=step, loss=1.0 / (step + 1))

        time.sleep(0.3)
        events = collector.collect(max_items=10)
        assert len(events) == 5
        assert events[-1].payload["loss"] == pytest.approx(0.2)

        stream.stop()
