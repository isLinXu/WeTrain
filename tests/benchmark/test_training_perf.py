"""Performance benchmarks for WeTrain training and runtime operations.

These tests measure hot-path latencies for training steps, agent decisions,
memory persistence, and dashboard exports. Run with::

    pytest tests/benchmark/ --benchmark-only

"""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from wetrain import (
    AdaptiveLRAgent,
    BaseAgent,
    DashboardExporter,
    DashboardSnapshot,
    EventLog,
    ExperimentMemory,
    MemoryGraph,
    MemoryRecord,
    RuntimeResult,
    TorchExperiment,
    TrainingState,
)
from wetrain.core.graph import Graph


class _TinyModel(nn.Module):
    """A tiny model for fast benchmark execution."""

    def __init__(self, in_features: int = 4, hidden: int = 8, out_features: int = 2) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden)
        self.fc2 = nn.Linear(hidden, out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(torch.relu(self.fc1(x)))


def _make_tiny_experiment(device: str = "cpu") -> TorchExperiment:
    """Build a TorchExperiment with a tiny model and synthetic data."""
    model = _TinyModel()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    inputs = torch.randn(16, 4)
    targets = torch.randint(0, 2, (16,))
    dataset = TensorDataset(inputs, targets)
    dataloader = DataLoader(dataset, batch_size=4)
    loss_fn = nn.CrossEntropyLoss()

    exp = TorchExperiment("benchmark-tiny")
    exp.torch(
        model=model,
        optimizer=optimizer,
        dataloader=dataloader,
        loss_fn=loss_fn,
        device=device,
    )
    exp.goal(max_steps=10, primary_metric="loss")
    return exp


class TestTorchStepBenchmarks:
    """Benchmark PyTorch training step latency."""

    @pytest.mark.benchmark
    def test_torch_step_latency(self, benchmark):
        exp = _make_tiny_experiment()
        adapter = exp.torch_adapter
        # Warm-up one step to ensure lazy init (compile, amp, etc.)
        from wetrain.core.runtime import RuntimeContext

        ctx = RuntimeContext(
            graph=exp.graph,
            state=TrainingState(),
            runtime=exp.torch_adapter,
        )
        adapter.step(ctx)

        def step_once():
            adapter.step(ctx)

        benchmark(step_once)


class TestAgentDecisionBenchmarks:
    """Benchmark agent decision latency."""

    @pytest.mark.benchmark
    def test_agent_decision_latency(self, benchmark):
        agent = AdaptiveLRAgent(patience=3, reduce_factor=0.5)
        state = TrainingState()
        state.learning_rate = 0.01
        state.metrics["loss"] = 1.0
        state.record_history(step=1)
        state.metrics["loss"] = 0.9
        state.record_history(step=2)
        state.metrics["loss"] = 0.85
        state.record_history(step=3)
        graph = Graph()

        def decide_once():
            agent.decide(graph, state)

        benchmark(decide_once)

    @pytest.mark.benchmark
    def test_agent_decision_latency_with_observe(self, benchmark):
        agent = AdaptiveLRAgent(patience=3, reduce_factor=0.5)
        state = TrainingState()
        state.learning_rate = 0.01
        state.metrics["loss"] = 0.85
        state.record_history(step=3)
        graph = Graph()

        def observe_and_decide():
            agent.observe(state)
            agent.decide(graph, state)

        benchmark(observe_and_decide)


class TestMemoryPersistBenchmarks:
    """Benchmark ExperimentMemory persistence latency."""

    @pytest.mark.benchmark
    def test_memory_persist_latency(self, benchmark):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "memory.jsonl"
            memory = ExperimentMemory(path=path)
            record = MemoryRecord(
                experiment="bench",
                step=1,
                metrics={"loss": 0.5},
                optimization={"lr": 0.01},
                representation={"activation": 0.1},
                runtime={"device": "cpu"},
                data={"batch_size": 4.0},
                diagnostics={},
                graph={},
            )

            def persist_once():
                memory.append(record)
                memory.flush()

            benchmark(persist_once)
            memory.close()

    @pytest.mark.benchmark
    def test_memory_persist_latency_async(self, benchmark):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "memory_async.jsonl"
            memory = ExperimentMemory(path=path, async_writes=True)
            record = MemoryRecord(
                experiment="bench",
                step=1,
                metrics={"loss": 0.5},
                optimization={"lr": 0.01},
                representation={"activation": 0.1},
                runtime={"device": "cpu"},
                data={"batch_size": 4.0},
                diagnostics={},
                graph={},
            )

            def persist_once():
                memory.append(record)
                memory.flush()

            benchmark(persist_once)
            memory.close()


class TestDashboardExportBenchmarks:
    """Benchmark dashboard export latency."""

    @pytest.mark.benchmark
    def test_dashboard_export_latency(self, benchmark):
        with tempfile.TemporaryDirectory() as tmpdir:
            exporter = DashboardExporter(output_dir=tmpdir)
            from wetrain.core.events import EventLog

            result = RuntimeResult(
                state=TrainingState(),
                graph=Graph(),
                events=EventLog(),
            )
            snapshot = DashboardSnapshot.from_result(
                experiment="bench",
                result=result,
                primary_metric="loss",
            )

            def export_once():
                exporter.export(snapshot)

            benchmark(export_once)

    @pytest.mark.benchmark
    def test_dashboard_export_latency_with_memory_graph(self, benchmark):
        with tempfile.TemporaryDirectory() as tmpdir:
            exporter = DashboardExporter(output_dir=tmpdir)
            result = RuntimeResult(
                state=TrainingState(),
                graph=Graph(),
                events=EventLog(),
            )
            mem_graph = MemoryGraph()
            snapshot = DashboardSnapshot.from_result(
                experiment="bench",
                result=result,
                primary_metric="loss",
                memory_graph=mem_graph,
            )

            def export_once():
                exporter.export(snapshot)

            benchmark(export_once)
