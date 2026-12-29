"""Unit tests for the Runtime Performance Harness reporter."""

from __future__ import annotations

import json

import pytest

from wetrain.harness import BottleneckAnalyzer, HarnessReporter, StepProfiler


class TestHarnessReporter:
    def _make_profiler(self, n: int = 25) -> StepProfiler:
        profiler = StepProfiler()
        for i in range(n):
            profiler.record(
                i + 1,
                {
                    "latency_breakdown": {
                        "total_ms": float(10 + i * 0.1),
                        "data_loading_ms": 1.0,
                        "forward_ms": 4.0,
                        "backward_ms": 3.0,
                        "optimizer_ms": 1.0,
                        "metric_collection_ms": 0.5,
                    }
                },
            )
        return profiler

    def test_to_dict_structure(self) -> None:
        profiler = self._make_profiler()
        analyzer = BottleneckAnalyzer()
        reporter = HarnessReporter(profiler=profiler, analyzer=analyzer)
        report = reporter.to_dict()
        assert report["version"] == "1.0"
        assert "summary" in report
        assert "trend" in report
        assert "slowest_steps" in report
        assert "bottlenecks" in report
        assert "records" in report
        assert "recommendations" in report
        assert isinstance(report["bottlenecks"], list)
        assert isinstance(report["records"], list)

    def test_to_dict_summary_has_stats(self) -> None:
        profiler = self._make_profiler()
        analyzer = BottleneckAnalyzer()
        reporter = HarnessReporter(profiler=profiler, analyzer=analyzer)
        report = reporter.to_dict()
        summary = report["summary"]
        assert "count" in summary
        assert summary["count"] == 25
        for stage in [
            "total_ms",
            "data_loading_ms",
            "forward_ms",
            "backward_ms",
            "optimizer_ms",
            "metric_collection_ms",
        ]:
            assert stage in summary
            assert "mean" in summary[stage]
            assert "p95" in summary[stage]

    def test_to_json_is_valid(self) -> None:
        profiler = self._make_profiler()
        analyzer = BottleneckAnalyzer()
        reporter = HarnessReporter(profiler=profiler, analyzer=analyzer)
        json_str = reporter.to_json()
        parsed = json.loads(json_str)
        assert parsed["version"] == "1.0"
        assert "summary" in parsed
        assert "bottlenecks" in parsed

    def test_to_markdown_contains_sections(self) -> None:
        profiler = self._make_profiler()
        analyzer = BottleneckAnalyzer()
        reporter = HarnessReporter(profiler=profiler, analyzer=analyzer)
        md = reporter.to_markdown()
        assert "# WeTrain Runtime Performance Report" in md
        assert "## Summary" in md
        assert "| Stage | Mean (ms) | P95 (ms) | P99 (ms) | Max (ms) |" in md
        assert "## Trend:" in md
        assert "## Slowest Steps" in md
        assert "## Bottlenecks" in md
        assert "## Actionable Recommendations" in md

    def test_to_markdown_empty_profiler(self) -> None:
        profiler = StepProfiler()
        analyzer = BottleneckAnalyzer()
        reporter = HarnessReporter(profiler=profiler, analyzer=analyzer)
        md = reporter.to_markdown()
        assert "# WeTrain Runtime Performance Report" in md
        # Should not crash even with empty data
        assert "## Summary" not in md
        assert "## Bottlenecks" not in md

    def test_recommendations_are_deduplicated(self) -> None:
        # Create records that trigger multiple bottlenecks with same recommendation
        profiler = StepProfiler()
        for i in range(20):
            profiler.record(
                i + 1,
                {
                    "latency_breakdown": {
                        "total_ms": 10.0,
                        "data_loading_ms": 5.0,
                        "forward_ms": 1.0,
                        "backward_ms": 1.0,
                        "optimizer_ms": 1.0,
                        "metric_collection_ms": 0.5,
                    }
                },
            )
        analyzer = BottleneckAnalyzer()
        reporter = HarnessReporter(profiler=profiler, analyzer=analyzer)
        report = reporter.to_dict()
        recommendations = report["recommendations"]
        # Each bottleneck should have a unique recommendation in the list
        assert len(recommendations) == len(set(recommendations))
