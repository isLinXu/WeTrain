"""Unit tests for the Runtime Performance Harness profiler."""

from __future__ import annotations

import pytest

from wetrain.harness import StepProfiler
from wetrain.harness.profiler import StepProfileRecord


class TestStepProfileRecord:
    def test_from_diagnostics_with_latency_breakdown(self) -> None:
        diagnostics = {
            "latency_breakdown": {
                "data_loading_ms": 1.0,
                "forward_ms": 2.0,
                "backward_ms": 3.0,
                "optimizer_ms": 4.0,
                "metric_collection_ms": 5.0,
                "total_ms": 15.0,
            },
            "step_latency_ms": 15.0,
        }
        record = StepProfileRecord.from_diagnostics(1, diagnostics)
        assert record.step == 1
        assert record.total_ms == 15.0
        assert record.data_loading_ms == 1.0
        assert record.forward_ms == 2.0
        assert record.backward_ms == 3.0
        assert record.optimizer_ms == 4.0
        assert record.metric_collection_ms == 5.0

    def test_from_diagnostics_fallback_to_step_latency_ms(self) -> None:
        diagnostics = {"step_latency_ms": 10.0}
        record = StepProfileRecord.from_diagnostics(2, diagnostics)
        assert record.step == 2
        assert record.total_ms == 10.0
        assert record.data_loading_ms == 0.0

    def test_from_diagnostics_missing_total_is_not_zero(self) -> None:
        with pytest.raises(ValueError, match="total_ms"):
            StepProfileRecord.from_diagnostics(3, {})

    def test_from_diagnostics_accepts_work_units(self) -> None:
        record = StepProfileRecord.from_diagnostics(
            3,
            {"latency_breakdown": {"total_ms": 12.0}, "work_units": 256, "work_unit_name": "tokens"},
        )
        assert record.work_units == 256.0
        assert record.work_unit_name == "tokens"
        assert record.work_unit_scope == "global"

    @pytest.mark.parametrize("value", [True, 0, -1, float("nan"), float("inf"), "8"])
    def test_from_diagnostics_rejects_invalid_work_unit_counts(self, value) -> None:
        with pytest.raises(ValueError, match="work_units"):
            StepProfileRecord.from_diagnostics(
                1, {"step_latency_ms": 1.0, "work_units": value, "work_unit_name": "tokens"}
            )

    def test_from_diagnostics_requires_complete_work_unit_declaration(self) -> None:
        with pytest.raises(ValueError, match="supplied together"):
            StepProfileRecord.from_diagnostics(
                1, {"step_latency_ms": 1.0, "work_units": 2}
            )
        with pytest.raises(ValueError, match="non-empty string"):
            StepProfileRecord.from_diagnostics(
                1, {"step_latency_ms": 1.0, "work_units": 2, "work_unit_name": "  "}
            )
        with pytest.raises(ValueError, match="work_unit_scope"):
            StepProfileRecord.from_diagnostics(
                1, {"step_latency_ms": 1.0, "work_unit_scope": "rank_local"}
            )

    def test_from_diagnostics_rejects_unknown_work_unit_scope(self) -> None:
        with pytest.raises(ValueError, match="work_unit_scope"):
            StepProfileRecord.from_diagnostics(
                1,
                {
                    "step_latency_ms": 1.0,
                    "work_units": 2,
                    "work_unit_name": "samples",
                    "work_unit_scope": "worker",
                },
            )



class TestStepProfiler:
    def test_record_adds_records(self) -> None:
        profiler = StepProfiler()
        diagnostics = {
            "latency_breakdown": {
                "total_ms": 10.0,
                "data_loading_ms": 1.0,
                "forward_ms": 2.0,
                "backward_ms": 3.0,
                "optimizer_ms": 4.0,
                "metric_collection_ms": 0.0,
            }
        }
        profiler.record(1, diagnostics)
        assert len(profiler.records) == 1
        assert profiler.records[0].step == 1

    def test_summary_returns_stats(self) -> None:
        profiler = StepProfiler()
        for i in range(5):
            profiler.record(
                i + 1,
                {
                    "latency_breakdown": {
                        "total_ms": float(10 + i),
                        "data_loading_ms": 1.0,
                        "forward_ms": 2.0,
                        "backward_ms": 3.0,
                        "optimizer_ms": 4.0,
                        "metric_collection_ms": 0.0,
                    }
                },
            )
        summary = profiler.summary()
        assert summary["count"] == 5
        assert summary["total_ms"]["mean"] == 12.0
        assert summary["total_ms"]["min"] == 10.0
        assert summary["total_ms"]["max"] == 14.0
        assert "p50" in summary["total_ms"]
        assert "p95" in summary["total_ms"]
        assert "p99" in summary["total_ms"]

    def test_summary_empty_returns_empty_dict(self) -> None:
        profiler = StepProfiler()
        assert profiler.summary() == {}

    def test_summary_reports_weighted_latency_per_work_unit(self) -> None:
        profiler = StepProfiler()
        profiler.record(1, {"step_latency_ms": 10.0, "work_units": 10, "work_unit_name": "samples"})
        profiler.record(2, {"step_latency_ms": 20.0, "work_units": 30, "work_unit_name": "samples"})

        work = profiler.summary()["work_units"]
        assert work == {
            "status": "complete",
            "unit_name": "samples",
            "scope": "global",
            "total_work_units": 40.0,
            "mean_latency_ms_per_work_unit": pytest.approx(0.75),
        }
        assert profiler.to_records()[1]["work_units"] == 30.0
        assert profiler.to_records()[1]["work_unit_scope"] == "global"

    def test_summary_marks_missing_or_changed_work_units(self) -> None:
        incomplete = StepProfiler()
        incomplete.record(1, {"step_latency_ms": 1.0, "work_units": 4, "work_unit_name": "tokens"})
        incomplete.record(2, {"step_latency_ms": 1.0})
        assert incomplete.summary()["work_units"]["status"] == "incomplete"

        inconsistent = StepProfiler()
        inconsistent.record(1, {"step_latency_ms": 1.0, "work_units": 4, "work_unit_name": "tokens"})
        inconsistent.record(2, {"step_latency_ms": 1.0, "work_units": 4, "work_unit_name": "samples"})
        assert inconsistent.summary()["work_units"]["status"] == "inconsistent"

    def test_slowest_steps_returns_top_n(self) -> None:
        profiler = StepProfiler()
        for i in range(10):
            profiler.record(
                i + 1,
                {
                    "latency_breakdown": {
                        "total_ms": float(i + 1),
                        "data_loading_ms": 1.0,
                        "forward_ms": 2.0,
                        "backward_ms": 3.0,
                        "optimizer_ms": 4.0,
                        "metric_collection_ms": 0.0,
                    }
                },
            )
        slowest = profiler.slowest_steps(n=3)
        assert len(slowest) == 3
        assert slowest[0]["step"] == 10
        assert slowest[0]["total_ms"] == 10.0
        assert slowest[1]["step"] == 9
        assert slowest[2]["step"] == 8

    def test_trend_insufficient_data(self) -> None:
        profiler = StepProfiler()
        for i in range(5):
            profiler.record(
                i + 1,
                {
                    "latency_breakdown": {
                        "total_ms": float(i + 1),
                    }
                },
            )
        trend = profiler.trend(window=10)
        assert trend["sufficient_data"] is False
        assert trend["total_ms_slope"] == 0.0

    def test_trend_sufficient_data(self) -> None:
        profiler = StepProfiler()
        for i in range(25):
            profiler.record(
                i + 1,
                {
                    "latency_breakdown": {
                        "total_ms": float(10 + i * 0.1),
                    }
                },
            )
        trend = profiler.trend(window=10)
        assert trend["sufficient_data"] is True
        assert trend["total_ms_slope"] > 0.0
        assert trend["total_ms_slope"] == pytest.approx(0.1, abs=0.01)

    def test_to_records_returns_plain_dicts(self) -> None:
        profiler = StepProfiler()
        profiler.record(
            1,
            {
                "latency_breakdown": {
                    "total_ms": 10.0,
                    "data_loading_ms": 1.0,
                    "forward_ms": 2.0,
                    "backward_ms": 3.0,
                    "optimizer_ms": 4.0,
                    "metric_collection_ms": 5.0,
                }
            },
        )
        records = profiler.to_records()
        assert len(records) == 1
        assert records[0]["step"] == 1
        assert records[0]["total_ms"] == 10.0
        assert records[0]["data_loading_ms"] == 1.0
        assert records[0]["forward_ms"] == 2.0
        assert records[0]["backward_ms"] == 3.0
        assert records[0]["optimizer_ms"] == 4.0
        assert records[0]["metric_collection_ms"] == 5.0
