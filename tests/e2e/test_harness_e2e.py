"""End-to-end tests for the Runtime Performance Harness."""

from __future__ import annotations

import tempfile

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from wetrain import TorchExperiment, TrainingState
from wetrain.core.runtime import RuntimeContext
from wetrain.harness import BottleneckAnalyzer, HarnessReporter, StepProfiler


class _TinyModel(nn.Module):
    """A tiny model for fast e2e test execution."""

    def __init__(self, in_features: int = 4, hidden: int = 8, out_features: int = 2) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden)
        self.fc2 = nn.Linear(hidden, out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(torch.relu(self.fc1(x)))


def _make_tiny_experiment(max_steps: int = 10) -> TorchExperiment:
    """Build a TorchExperiment with a tiny model and synthetic data."""
    model = _TinyModel()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    inputs = torch.randn(16, 4)
    targets = torch.randint(0, 2, (16,))
    dataset = TensorDataset(inputs, targets)
    dataloader = DataLoader(dataset, batch_size=4)
    loss_fn = nn.CrossEntropyLoss()

    exp = TorchExperiment("harness-e2e")
    exp.torch(
        model=model,
        optimizer=optimizer,
        dataloader=dataloader,
        loss_fn=loss_fn,
        device="cpu",
    )
    exp.goal(max_steps=max_steps, primary_metric="loss")
    return exp


def test_latency_breakdown_in_diagnostics() -> None:
    """Verify that latency_breakdown appears in state.diagnostics after training."""
    with tempfile.TemporaryDirectory() as tmpdir:
        exp = _make_tiny_experiment(max_steps=10)
        exp.artifacts(tmpdir)
        result = exp.run()

    diagnostics = result.state.diagnostics.to_dict()
    assert "latency_breakdown" in diagnostics, f"latency_breakdown missing in diagnostics: {list(diagnostics.keys())}"
    breakdown = diagnostics["latency_breakdown"]
    assert "data_loading_ms" in breakdown
    assert "forward_ms" in breakdown
    assert "backward_ms" in breakdown
    assert "optimizer_ms" in breakdown
    assert "metric_collection_ms" in breakdown
    assert "total_ms" in breakdown
    assert breakdown["total_ms"] > 0.0


def test_harness_profiler_end_to_end() -> None:
    """Use StepProfiler with real experiment diagnostics."""
    with tempfile.TemporaryDirectory() as tmpdir:
        exp = _make_tiny_experiment(max_steps=10)
        exp.artifacts(tmpdir)
        result = exp.run()

    profiler = StepProfiler()
    diagnostics = result.state.diagnostics.to_dict()
    breakdown = diagnostics.get("latency_breakdown", {})
    profiler.record(1, diagnostics)

    assert len(profiler.records) == 1
    assert profiler.records[0].total_ms == breakdown["total_ms"]

    summary = profiler.summary()
    assert summary["count"] == 1
    assert summary["total_ms"]["mean"] == breakdown["total_ms"]


def test_harness_analyzer_end_to_end() -> None:
    """Use BottleneckAnalyzer with real experiment profiling data."""
    with tempfile.TemporaryDirectory() as tmpdir:
        exp = _make_tiny_experiment(max_steps=10)
        exp.artifacts(tmpdir)
        result = exp.run()

    diagnostics = result.state.diagnostics.to_dict()
    breakdown = diagnostics.get("latency_breakdown", {})
    records = [breakdown]

    analyzer = BottleneckAnalyzer()
    bottlenecks = analyzer.analyze(records)
    assert isinstance(bottlenecks, list)
    # No crash is the main success criterion for a single step


def test_harness_reporter_end_to_end() -> None:
    """Use HarnessReporter end-to-end with real experiment data."""
    with tempfile.TemporaryDirectory() as tmpdir:
        exp = _make_tiny_experiment(max_steps=10)
        exp.artifacts(tmpdir)
        result = exp.run()

    diagnostics = result.state.diagnostics.to_dict()
    profiler = StepProfiler()
    profiler.record(1, diagnostics)

    analyzer = BottleneckAnalyzer()
    reporter = HarnessReporter(profiler=profiler, analyzer=analyzer)

    report_dict = reporter.to_dict()
    assert "version" in report_dict
    assert "summary" in report_dict
    assert "bottlenecks" in report_dict

    report_json = reporter.to_json()
    assert isinstance(report_json, str)
    assert "version" in report_json

    report_md = reporter.to_markdown()
    assert "# WeTrain Runtime Performance Report" in report_md
    assert "## Summary" in report_md


def test_harness_with_multiple_steps() -> None:
    """Run multiple steps and verify profiler aggregates correctly."""
    with tempfile.TemporaryDirectory() as tmpdir:
        exp = _make_tiny_experiment(max_steps=5)
        exp.artifacts(tmpdir)
        result = exp.run()

    profiler = StepProfiler()
    diagnostics = result.state.diagnostics.to_dict()
    # Record the same breakdown multiple times to simulate multi-step profiling
    for i in range(5):
        profiler.record(i + 1, diagnostics)

    assert len(profiler.records) == 5
    summary = profiler.summary()
    assert summary["count"] == 5

    slowest = profiler.slowest_steps(n=3)
    assert len(slowest) == 3

    analyzer = BottleneckAnalyzer()
    reporter = HarnessReporter(profiler=profiler, analyzer=analyzer)
    md = reporter.to_markdown()
    assert "## Summary" in md
    assert "## Slowest Steps" in md


def test_harness_no_crash_with_empty_experiment() -> None:
    """Verify harness tools do not crash when given minimal data."""
    profiler = StepProfiler()
    analyzer = BottleneckAnalyzer()
    reporter = HarnessReporter(profiler=profiler, analyzer=analyzer)

    report_dict = reporter.to_dict()
    assert report_dict["version"] == "1.0"
    assert report_dict["summary"] == {}
    assert report_dict["bottlenecks"] == []
    assert report_dict["records"] == []

    report_json = reporter.to_json()
    assert isinstance(report_json, str)

    report_md = reporter.to_markdown()
    assert "# WeTrain Runtime Performance Report" in report_md
