"""Unit tests for the Runtime Performance Harness bottleneck analyzer."""

from __future__ import annotations

import pytest

from wetrain.harness import BottleneckAnalyzer, BottleneckSeverity


class TestBottleneckAnalyzer:
    def _make_records(self, **overrides) -> list[dict]:
        defaults = {
            "total_ms": 10.0,
            "data_loading_ms": 1.0,
            "forward_ms": 2.0,
            "backward_ms": 3.0,
            "optimizer_ms": 1.0,
            "metric_collection_ms": 0.5,
        }
        defaults.update(overrides)
        return [defaults.copy() for _ in range(20)]

    def test_empty_records_returns_empty(self) -> None:
        analyzer = BottleneckAnalyzer()
        assert analyzer.analyze([]) == []

    def test_data_loading_bottleneck_high(self) -> None:
        analyzer = BottleneckAnalyzer()
        records = self._make_records(data_loading_ms=5.0, total_ms=10.0)
        bottlenecks = analyzer.analyze(records)
        data_bottlenecks = [b for b in bottlenecks if b.category == "data_loading"]
        assert len(data_bottlenecks) == 1
        assert data_bottlenecks[0].severity == BottleneckSeverity.HIGH
        assert "50.0%" in data_bottlenecks[0].message

    def test_data_loading_bottleneck_low(self) -> None:
        analyzer = BottleneckAnalyzer()
        records = self._make_records(data_loading_ms=2.0, total_ms=10.0)
        bottlenecks = analyzer.analyze(records)
        data_bottlenecks = [b for b in bottlenecks if b.category == "data_loading"]
        assert len(data_bottlenecks) == 1
        assert data_bottlenecks[0].severity == BottleneckSeverity.LOW

    def test_forward_bottleneck_critical(self) -> None:
        analyzer = BottleneckAnalyzer()
        records = self._make_records(forward_ms=6.0, total_ms=10.0)
        bottlenecks = analyzer.analyze(records)
        forward_bottlenecks = [b for b in bottlenecks if b.category == "forward"]
        assert len(forward_bottlenecks) == 1
        assert forward_bottlenecks[0].severity == BottleneckSeverity.CRITICAL
        assert "60.0%" in forward_bottlenecks[0].message

    def test_backward_bottleneck_critical(self) -> None:
        analyzer = BottleneckAnalyzer()
        records = self._make_records(backward_ms=6.0, total_ms=10.0)
        bottlenecks = analyzer.analyze(records)
        backward_bottlenecks = [b for b in bottlenecks if b.category == "backward"]
        assert len(backward_bottlenecks) == 1
        assert backward_bottlenecks[0].severity == BottleneckSeverity.CRITICAL
        assert "60.0%" in backward_bottlenecks[0].message

    def test_memory_leak_trend(self) -> None:
        analyzer = BottleneckAnalyzer()
        records = [{"total_ms": float(10 + i * 0.1)} for i in range(25)]
        bottlenecks = analyzer.analyze(records)
        trend_bottlenecks = [b for b in bottlenecks if b.category == "memory_leak"]
        assert len(trend_bottlenecks) == 1
        assert trend_bottlenecks[0].severity == BottleneckSeverity.MEDIUM
        assert "0.1000ms per step" in trend_bottlenecks[0].message

    def test_high_variance(self) -> None:
        analyzer = BottleneckAnalyzer()
        records = [
            {"total_ms": 10.0},
            {"total_ms": 100.0},
            {"total_ms": 10.0},
            {"total_ms": 100.0},
            {"total_ms": 10.0},
            {"total_ms": 100.0},
            {"total_ms": 10.0},
            {"total_ms": 100.0},
            {"total_ms": 10.0},
            {"total_ms": 100.0},
        ]
        bottlenecks = analyzer.analyze(records)
        variance_bottlenecks = [b for b in bottlenecks if b.category == "variance"]
        assert len(variance_bottlenecks) == 1
        assert variance_bottlenecks[0].severity == BottleneckSeverity.LOW
        assert "CV=" in variance_bottlenecks[0].message

    def test_no_false_positives_when_healthy(self) -> None:
        analyzer = BottleneckAnalyzer()
        records = self._make_records()
        bottlenecks = analyzer.analyze(records)
        # Healthy records should not trigger forward/backward/data critical/high
        critical = [b for b in bottlenecks if b.severity == BottleneckSeverity.CRITICAL]
        high = [b for b in bottlenecks if b.severity == BottleneckSeverity.HIGH]
        assert len(critical) == 0
        assert len(high) == 0

    def test_optimizer_bottleneck_medium(self) -> None:
        analyzer = BottleneckAnalyzer()
        records = self._make_records(optimizer_ms=4.0, total_ms=10.0)
        bottlenecks = analyzer.analyze(records)
        opt_bottlenecks = [b for b in bottlenecks if b.category == "optimizer"]
        assert len(opt_bottlenecks) == 1
        assert opt_bottlenecks[0].severity == BottleneckSeverity.MEDIUM

    def test_metric_collection_bottleneck_low(self) -> None:
        analyzer = BottleneckAnalyzer()
        records = self._make_records(metric_collection_ms=2.0, total_ms=10.0)
        bottlenecks = analyzer.analyze(records)
        metric_bottlenecks = [b for b in bottlenecks if b.category == "metric_collection"]
        assert len(metric_bottlenecks) == 1
        assert metric_bottlenecks[0].severity == BottleneckSeverity.LOW

    def test_severity_sorting_order(self) -> None:
        analyzer = BottleneckAnalyzer()
        records = self._make_records(
            forward_ms=6.0,
            backward_ms=6.0,
            data_loading_ms=5.0,
            total_ms=10.0,
        )
        bottlenecks = analyzer.analyze(records)
        severities = [b.severity for b in bottlenecks]
        # Critical should come before high
        critical_indices = [i for i, s in enumerate(severities) if s == BottleneckSeverity.CRITICAL]
        high_indices = [i for i, s in enumerate(severities) if s == BottleneckSeverity.HIGH]
        assert all(c < min(high_indices or [len(severities)]) for c in critical_indices)
