"""Unit tests for harness benchmark comparison reporting."""

from __future__ import annotations

import json
import tempfile
from argparse import Namespace
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from wetrain.cli.handlers import _extract_harness_records, _print_benchmark_table, handle_harness_benchmark
from wetrain.core.events import EventLog
from wetrain.core.graph import Graph
from wetrain.core.runtime_types import RuntimeResult
from wetrain.core.state import TrainingState
from wetrain.harness import HarnessReporter
from wetrain.harness.analyzer import BottleneckAnalyzer
from wetrain.harness.profiler import StepProfiler


def _make_result(mean_total_ms: float, steps: int = 10) -> RuntimeResult:
    state = TrainingState(status="max_steps_reached")
    state.step = steps
    state.history = {
        "metrics.step_latency_ms": [(i + 1, mean_total_ms + i * 0.01) for i in range(steps)],
    }
    return RuntimeResult(state=state, graph=Graph(), events=EventLog())


def _make_mock_factory(results: list[RuntimeResult]):
    idx = [0]

    def factory():
        exp = MagicMock()
        exp.goal_config = MagicMock()
        exp.goal_config.max_steps = 10
        exp.name = "test-exp"
        exp.artifacts.return_value = exp
        exp.runtime.return_value = exp
        exp.run.return_value = results[idx[0]]
        idx[0] += 1
        return exp, lambda ctx: {}

    return factory


def _make_args(**overrides) -> Namespace:
    defaults = {
        "factory": "dummy:factory",
        "root": ".",
        "output": None,
        "json": False,
        "wandb_project": None,
        "wandb_entity": None,
        "wandb_name": None,
        "wandb_offline": False,
        "swanlab_project": None,
        "swanlab_name": None,
        "swanlab_mode": None,
        "tensorboard_dir": None,
        "track_interval": 1,
        "track_metrics": None,
        "no_system_metrics": False,
    }
    defaults.update(overrides)
    return Namespace(**defaults)


def _make_work_report(
    records: list[tuple[int, float, float]], *, training_steps: int, warmup_steps: int = 1, unit: str = "samples"
) -> dict:
    profiler = StepProfiler()
    for step, total_ms, units in records:
        profiler.record(
            step,
            {"step_latency_ms": total_ms, "work_units": units, "work_unit_name": unit},
        )
    return HarnessReporter(
        profiler,
        BottleneckAnalyzer(),
        run_status="completed",
        training_steps=training_steps,
        warmup_steps=warmup_steps,
    ).to_dict()


class TestHandleHarnessBenchmark:
    def test_json_output_comparison_structure(self, capsys):
        results = [_make_result(10.0), _make_result(5.0)]
        with tempfile.TemporaryDirectory() as tmpdir:
            config_path = Path(tmpdir) / "config.json"
            config_path.write_text(json.dumps([{"name": "slow"}, {"name": "fast"}]))
            args = _make_args(config=str(config_path), json=True, root=tmpdir)
            with patch(
                "wetrain.cli.handlers.load_workload_factory",
                return_value=_make_mock_factory(results),
            ):
                ret = handle_harness_benchmark(args)
            assert ret == 0
            captured = capsys.readouterr()
            output = json.loads(captured.out)
            assert "configs" in output
            assert "summary" in output
            assert "winner" in output
            assert "recommendations" in output
            assert output["winner"] == 1
            assert output["summary"]["best_index"] == 1
            assert output["summary"]["worst_index"] == 0
            assert output["summary"]["speedup_ratio"] == pytest.approx(2.0, abs=0.1)

    def test_table_output_has_winner_column(self, capsys):
        results = [_make_result(10.0), _make_result(5.0)]
        with tempfile.TemporaryDirectory() as tmpdir:
            config_path = Path(tmpdir) / "config.json"
            config_path.write_text(json.dumps([{"name": "slow"}, {"name": "fast"}]))
            args = _make_args(config=str(config_path), root=tmpdir)
            with patch(
                "wetrain.cli.handlers.load_workload_factory",
                return_value=_make_mock_factory(results),
            ):
                ret = handle_harness_benchmark(args)
            assert ret == 0
            captured = capsys.readouterr()
            assert "| Config | Train Steps | Warmup | Timed Samples | Work Units | Ranked Mean (ms) |" in captured.out
            assert "**" in captured.out
            assert "✓" in captured.out

    def test_table_output_shows_recommendations(self, capsys):
        # Create a result that triggers a bottleneck with a recommendation
        state = TrainingState(status="max_steps_reached")
        state.step = 20
        state.history = {
            "metrics.step_latency_ms": [(i + 1, 10.0) for i in range(20)],
            "metrics.data_loading_ms": [(i + 1, 5.0) for i in range(20)],
        }
        result = RuntimeResult(state=state, graph=Graph(), events=EventLog())

        with tempfile.TemporaryDirectory() as tmpdir:
            config_path = Path(tmpdir) / "config.json"
            config_path.write_text(json.dumps([{"name": "slow"}]))
            args = _make_args(config=str(config_path), root=tmpdir)
            with patch(
                "wetrain.cli.handlers.load_workload_factory",
                return_value=_make_mock_factory([result]),
            ):
                ret = handle_harness_benchmark(args)
            assert ret == 0
            captured = capsys.readouterr()
            assert "## Actionable Recommendations" in captured.out
            assert "1." in captured.out

    def test_output_file_saves_raw_results(self):
        results = [_make_result(10.0)]
        with tempfile.TemporaryDirectory() as tmpdir:
            config_path = Path(tmpdir) / "config.json"
            config_path.write_text(json.dumps([{"name": "slow"}]))
            output_path = Path(tmpdir) / "output.json"
            args = _make_args(config=str(config_path), root=tmpdir, output=str(output_path))
            with patch(
                "wetrain.cli.handlers.load_workload_factory",
                return_value=_make_mock_factory(results),
            ):
                ret = handle_harness_benchmark(args)
            assert ret == 0
            assert output_path.exists()
            data = json.loads(output_path.read_text())
            assert isinstance(data, list)
            assert len(data) == 1
            assert "config" in data[0]
            assert "report" in data[0]


class TestPrintBenchmarkTable:
    def test_empty_results(self, capsys):
        _print_benchmark_table([])
        captured = capsys.readouterr()
        assert "## Benchmark Comparison" in captured.out
        assert "Winner?" in captured.out

    def test_highlights_best_config(self, capsys):
        profiler_slow = StepProfiler()
        for i in range(10):
            profiler_slow.record(i + 1, {"latency_breakdown": {"total_ms": 10.0}})
        report_slow = HarnessReporter(
            profiler_slow, BottleneckAnalyzer(), run_status="completed", training_steps=10
        ).to_dict()

        profiler_fast = StepProfiler()
        for i in range(10):
            profiler_fast.record(i + 1, {"latency_breakdown": {"total_ms": 5.0}})
        report_fast = HarnessReporter(
            profiler_fast, BottleneckAnalyzer(), run_status="completed", training_steps=10
        ).to_dict()

        results = [
            {"config": {"name": "slow"}, "report": report_slow},
            {"config": {"name": "fast"}, "report": report_fast},
        ]
        _print_benchmark_table(results)
        captured = capsys.readouterr()
        assert "**{\"name\": \"fast\"}**" in captured.out
        assert "✓" in captured.out
        assert "Ranked Mean (ms)" in captured.out


class TestComparisonSummary:
    def test_empty_reports(self):
        result = HarnessReporter.comparison_summary([])
        assert result["configs"] == []
        assert result["winner"] is None
        assert result["recommendations"] == []

    def test_winner_selection(self):
        profiler_slow = StepProfiler()
        for i in range(10):
            profiler_slow.record(i + 1, {"latency_breakdown": {"total_ms": 10.0}})
        report_slow = HarnessReporter(
            profiler_slow, BottleneckAnalyzer(), run_status="completed", training_steps=10
        ).to_dict()

        profiler_fast = StepProfiler()
        for i in range(10):
            profiler_fast.record(i + 1, {"latency_breakdown": {"total_ms": 5.0}})
        report_fast = HarnessReporter(
            profiler_fast, BottleneckAnalyzer(), run_status="completed", training_steps=10
        ).to_dict()

        result = HarnessReporter.comparison_summary([report_slow, report_fast])
        assert result["winner"] == 1
        assert result["summary"]["best_index"] == 1
        assert result["summary"]["worst_index"] == 0
        assert result["summary"]["speedup_ratio"] == pytest.approx(2.0)

    def test_per_config_bottleneck_count(self):
        profiler_no = StepProfiler()
        for i in range(10):
            profiler_no.record(i + 1, {"latency_breakdown": {"total_ms": 1.0}})
        report_no = HarnessReporter(
            profiler_no, BottleneckAnalyzer(), run_status="completed", training_steps=10
        ).to_dict()

        profiler_yes = StepProfiler()
        for i in range(20):
            profiler_yes.record(
                i + 1,
                {"latency_breakdown": {"total_ms": 10.0, "data_loading_ms": 5.0}},
            )
        report_yes = HarnessReporter(
            profiler_yes, BottleneckAnalyzer(), run_status="completed", training_steps=20
        ).to_dict()

        result = HarnessReporter.comparison_summary([report_no, report_yes])
        assert result["configs"][0]["bottleneck_count"] == 0
        assert result["configs"][1]["bottleneck_count"] > 0

    def test_recommendations_from_winner(self):
        profiler = StepProfiler()
        for i in range(20):
            profiler.record(
                i + 1,
                {"latency_breakdown": {"total_ms": 10.0, "data_loading_ms": 5.0}},
            )
        report = HarnessReporter(profiler, BottleneckAnalyzer(), run_status="completed").to_dict()
        assert len(report["recommendations"]) > 0

        result = HarnessReporter.comparison_summary([report])
        assert result["winner"] == 0
        assert result["recommendations"] == report["recommendations"]

    def test_work_unit_comparison_accepts_different_step_and_sample_counts(self):
        slow = _make_work_report(
            [(2, 4.0, 2), (3, 4.0, 2), (4, 4.0, 2), (5, 4.0, 2)], training_steps=10
        )
        fast = _make_work_report([(2, 7.0, 4), (3, 7.0, 4)], training_steps=6)

        result = HarnessReporter.comparison_summary([slow, fast])

        assert result["winner"] == 1
        assert result["configs"][0]["comparison_mean_ms"] == pytest.approx(2.0)
        assert result["configs"][1]["comparison_mean_ms"] == pytest.approx(1.75)
        assert result["summary"]["speedup_ratio"] == pytest.approx(2.0 / 1.75)
        assert result["summary"]["measurement_basis"] == "per_work_unit_latency"

    @pytest.mark.parametrize(
        "other, expected_reason",
        [
            (_make_work_report([(2, 7.0, 4), (3, 7.0, 4)], training_steps=6, unit="tokens"), "same work-unit name"),
            (_make_work_report([(2, 7.0, 5), (3, 7.0, 5)], training_steps=6), "equal total measured work"),
        ],
    )
    def test_work_unit_comparison_rejects_incomparable_work(self, other, expected_reason):
        first = _make_work_report([(2, 4.0, 2), (3, 4.0, 2)], training_steps=6)

        result = HarnessReporter.comparison_summary([first, other])

        assert result["winner"] is None
        assert all(not config["eligible"] for config in result["configs"])
        assert expected_reason in result["configs"][0]["exclusion_reason"]

    def test_partial_work_units_cannot_fall_back_to_per_step_ranking(self):
        profiler = StepProfiler()
        profiler.record(1, {"step_latency_ms": 4.0, "work_units": 2, "work_unit_name": "samples"})
        profiler.record(2, {"step_latency_ms": 4.0})
        report = HarnessReporter(
            profiler, BottleneckAnalyzer(), run_status="completed", training_steps=2
        ).to_dict()

        result = HarnessReporter.comparison_summary([report])

        assert report["measurement_basis"] == "incomplete_work_units"
        assert result["winner"] is None
        assert result["configs"][0]["eligible"] is False

    def test_rank_local_work_counts_cannot_be_compared_as_global_work(self):
        profiler = StepProfiler()
        profiler.record(
            1,
            {
                "step_latency_ms": 4.0,
                "work_units": 2,
                "work_unit_name": "samples",
                "work_unit_scope": "rank_local",
            },
        )
        report = HarnessReporter(
            profiler, BottleneckAnalyzer(), run_status="completed", training_steps=1
        ).to_dict()

        result = HarnessReporter.comparison_summary([report])

        assert report["measurement_basis"] == "invalid_work_units"
        assert result["winner"] is None
        assert "invalid" in result["configs"][0]["exclusion_reason"]

    def test_raw_work_unit_records_must_match_summary(self):
        report = _make_work_report([(1, 4.0, 2), (2, 4.0, 2)], training_steps=2)
        report["records"][0]["work_units"] = 3

        result = HarnessReporter.comparison_summary([report])

        assert result["winner"] is None
        assert "summary total work units" in result["configs"][0]["exclusion_reason"]

    def test_cli_history_extraction_preserves_per_step_work_units_and_names(self):
        state = TrainingState(status="completed")
        state.step = 2
        state.history = {
            "metrics.step_latency_ms": [(1, 5.0), (2, 6.0)],
            "data.work_units": [(1, 8.0), (2, 4.0)],
        }
        state.categorical_history = {"data.work_unit_name": [(1, "tokens"), (2, "tokens")]}
        state.data = {"work_units": 4.0, "work_unit_name": "tokens"}
        profiler = _extract_harness_records(RuntimeResult(state=state, graph=Graph(), events=EventLog()))

        records = profiler.to_records()
        assert [record["work_units"] for record in records] == [8.0, 4.0]
        assert [record["work_unit_name"] for record in records] == ["tokens", "tokens"]

    def test_cli_history_extraction_rejects_unit_name_without_count(self):
        state = TrainingState(status="completed")
        state.step = 1
        state.history = {"metrics.step_latency_ms": [(1, 5.0)]}
        state.categorical_history = {"data.work_unit_name": [(1, "tokens")]}

        profiler = _extract_harness_records(RuntimeResult(state=state, graph=Graph(), events=EventLog()))

        assert profiler.records == []
        assert "supplied together" in profiler.rejected_samples[0]["reason"]
