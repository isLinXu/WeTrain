"""Report generation for Runtime Performance Harness."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from .analyzer import BottleneckAnalyzer
from .profiler import StepProfiler


@dataclass
class HarnessReporter:
    """Generate structured reports from profiling data and bottleneck analysis."""

    profiler: StepProfiler
    analyzer: BottleneckAnalyzer
    run_status: str | None = None
    training_steps: int | None = None
    warmup_steps: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Generate a JSON-serializable report dict."""
        records = self.profiler.to_records()
        bottlenecks = self.analyzer.analyze(records)
        summary = self.profiler.summary()
        trend = self.profiler.trend()
        slowest = self.profiler.slowest_steps(n=5)
        work_status = summary.get("work_units", {}).get("status")
        measurement_basis = {
            "complete": "per_work_unit_latency",
            "incomplete": "incomplete_work_units",
            "inconsistent": "inconsistent_work_units",
            "invalid": "invalid_work_units",
        }.get(work_status, "per_step_latency")

        return {
            "version": "1.0",
            "status": self.run_status,
            "training_steps": self.training_steps,
            "warmup_steps": self.warmup_steps,
            "measurement_basis": measurement_basis,
            "rejected_samples": list(self.profiler.rejected_samples),
            "summary": summary,
            "trend": trend,
            "slowest_steps": slowest,
            "bottlenecks": [b.to_dict() for b in bottlenecks],
            "records": records,
            "recommendations": self._build_recommendations(bottlenecks),
        }

    def to_json(self, indent: int | None = 2) -> str:
        """Generate a JSON string."""
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True)

    def to_markdown(self) -> str:
        """Generate a Markdown report."""
        lines: list[str] = []
        lines.append("# WeTrain Runtime Performance Report")
        lines.append("")
        lines.append(
            f"Run status: {self.run_status or 'unknown'}; training steps: {self.training_steps}; "
            f"warmup steps excluded: {self.warmup_steps}; "
            f"rejected timing samples: {len(self.profiler.rejected_samples)}."
        )
        lines.append("")

        summary = self.profiler.summary()
        if summary:
            lines.append("## Summary")
            lines.append("")
            work = summary.get("work_units", {})
            if work.get("status") == "complete":
                lines.append(
                    f"Measured work: {work['total_work_units']:g} {work['unit_name']}; "
                    f"mean latency: {work['mean_latency_ms_per_work_unit']:.6f} ms/{work['unit_name']}."
                )
                lines.append("")
            lines.append("| Stage | Mean (ms) | P95 (ms) | P99 (ms) | Max (ms) |")
            lines.append("|-------|-----------|----------|----------|----------|")
            for stage in [
                "total_ms",
                "data_loading_ms",
                "forward_ms",
                "backward_ms",
                "optimizer_ms",
                "metric_collection_ms",
            ]:
                stats = summary.get(stage, {})
                if stats:
                    lines.append(
                        f"| {stage} | {stats.get('mean', 0):.3f} | "
                        f"{stats.get('p95', 0):.3f} | {stats.get('p99', 0):.3f} | {stats.get('max', 0):.3f} |"
                    )
            lines.append("")

        trend = self.profiler.trend()
        if trend.get("sufficient_data"):
            slope = trend.get("total_ms_slope", 0.0)
            lines.append(f"## Trend: step latency slope = {slope:.6f} ms/step")
            lines.append("")
            if slope > 0.01:
                lines.append("> **Warning**: Latency is trending upward. Possible memory leak or degradation."
                )
            else:
                lines.append("> Latency is stable.")
            lines.append("")

        slowest = self.profiler.slowest_steps(n=5)
        if slowest:
            lines.append("## Slowest Steps")
            lines.append("")
            lines.append("| Step | Total (ms) | Forward (ms) | Backward (ms) | Optimizer (ms) |")
            lines.append("|------|------------|--------------|---------------|----------------|")
            for r in slowest:
                lines.append(
                    f"| {r['step']} | {r['total_ms']:.3f} | {r.get('forward_ms', 0):.3f} | "
                    f"{r.get('backward_ms', 0):.3f} | {r.get('optimizer_ms', 0):.3f} |"
                )
            lines.append("")

        records = self.profiler.to_records()
        bottlenecks = self.analyzer.analyze(records)
        if bottlenecks:
            lines.append("## Bottlenecks")
            lines.append("")
            for b in bottlenecks:
                emoji = {
                    "critical": "🔴",
                    "high": "🟠",
                    "medium": "🟡",
                    "low": "🔵",
                    "info": "⚪",
                }.get(b.severity.value, "⚪")
                lines.append(f"### {emoji} {b.category} ({b.severity.value})")
                lines.append("")
                lines.append(f"**Message:** {b.message}")
                lines.append("")
                lines.append(f"**Recommendation:** {b.recommendation}")
                lines.append("")
            lines.append("")

        recommendations = self._build_recommendations(bottlenecks)
        if recommendations:
            lines.append("## Actionable Recommendations")
            lines.append("")
            for i, rec in enumerate(recommendations, 1):
                lines.append(f"{i}. {rec}")
            lines.append("")

        return "\n".join(lines)

    def emit_to_tracker(self, tracker_hub: Any) -> None:
        """Emit harness performance metrics to a TrackerHub.

        Logs summary stats, bottleneck counts, severity scores per category,
        slowest step latency, and trend slope as scalars.
        """
        if tracker_hub is None:
            return
        report = self.to_dict()
        summary = report.get("summary", {})
        total_stats = summary.get("total_ms", {})
        bottlenecks = report.get("bottlenecks", [])
        trend = report.get("trend", {})
        slowest = report.get("slowest_steps", [])

        metrics: dict[str, float] = {}
        if total_stats:
            metrics["harness/summary_mean_total_ms"] = total_stats.get("mean", 0.0)
        work_summary = summary.get("work_units", {})
        if work_summary.get("status") == "complete":
            metrics["harness/mean_latency_ms_per_work_unit"] = work_summary[
                "mean_latency_ms_per_work_unit"
            ]
            metrics["harness/total_work_units"] = work_summary["total_work_units"]
        metrics["harness/bottleneck_count"] = float(len(bottlenecks))
        metrics["harness/valid_sample_count"] = float(summary.get("count", 0))
        metrics["harness/rejected_sample_count"] = float(len(self.profiler.rejected_samples))

        severity_map = {
            "critical": 5.0,
            "high": 4.0,
            "medium": 3.0,
            "low": 2.0,
            "info": 1.0,
        }
        for b in bottlenecks:
            category = b.get("category", "unknown")
            metrics[f"harness/bottleneck/{category}"] = severity_map.get(b.get("severity", "info"), 1.0)

        if slowest:
            metrics["harness/slowest_step_ms"] = max(s.get("total_ms", 0.0) for s in slowest)

        if trend.get("sufficient_data"):
            metrics["harness/trend_slope"] = trend.get("total_ms_slope", 0.0)

        if metrics:
            try:
                tracker_hub.log_scalars(metrics)
            except Exception:
                pass

    def _build_recommendations(self, bottlenecks: list[Any]) -> list[str]:
        """Build a deduplicated list of actionable recommendations."""
        seen: set[str] = set()
        recommendations: list[str] = []
        for b in bottlenecks:
            rec = b.recommendation
            if rec not in seen:
                seen.add(rec)
                recommendations.append(rec)
        return recommendations

    @staticmethod
    def comparison_summary(reports: list[dict[str, Any]]) -> dict[str, Any]:
        """Rank successful runs with usable timing evidence; preserve input indices."""
        def number(value: Any) -> float | None:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                return None
            try:
                value = float(value)
            except (ValueError, OverflowError):
                return None
            return value if math.isfinite(value) and value >= 0 else None

        configs: list[dict[str, Any]] = []
        for report in reports:
            summary = report.get("summary", {})
            summary = summary if isinstance(summary, Mapping) else {}
            total_stats = summary.get("total_ms", {})
            total_stats = total_stats if isinstance(total_stats, Mapping) else {}
            mean = number(total_stats.get("mean"))
            count = summary.get("count", 0)
            status = report.get("status")
            training_steps = report.get("training_steps")
            warmup_steps = report.get("warmup_steps")
            measurement_basis = report.get("measurement_basis")
            raw_records = report.get("records")
            work_summary = summary.get("work_units", {})
            work_summary = work_summary if isinstance(work_summary, Mapping) else {}
            work_status = work_summary.get("status", "unavailable")
            work_unit_name = work_summary.get("unit_name")
            work_unit_scope = work_summary.get("scope", "global")
            total_work_units = number(work_summary.get("total_work_units"))
            mean_per_work_unit = number(work_summary.get("mean_latency_ms_per_work_unit"))
            timed_step_ids: tuple[int, ...] | None = None
            reason = None
            if status not in ("completed", "goal_reached", "max_steps_reached", "stopped"):
                reason = "missing or unsuccessful run status"
            elif report.get("profiling_error"):
                reason = "profiling failed"
            elif type(count) is not int or count <= 0:
                reason = "no positive integer timing sample count"
            elif report.get("rejected_samples"):
                reason = "profile contains rejected timing samples"
            elif mean is None or mean <= 0:
                reason = "mean latency must be finite and positive"
            elif training_steps is not None and (type(training_steps) is not int or training_steps < 0):
                reason = "training_steps must be a non-negative integer when supplied"
            elif warmup_steps is not None and (type(warmup_steps) is not int or warmup_steps < 0):
                reason = "warmup_steps must be a non-negative integer when supplied"
            elif measurement_basis is not None and (
                not isinstance(measurement_basis, str) or not measurement_basis
            ):
                reason = "measurement_basis must be a non-empty string when supplied"
            elif measurement_basis == "per_work_unit_latency":
                if work_status != "complete":
                    reason = "work-unit comparison requires complete work-unit evidence"
                elif not isinstance(work_unit_name, str) or not work_unit_name.strip():
                    reason = "work-unit comparison requires a non-empty unit name"
                elif work_unit_scope != "global":
                    reason = "work-unit comparison requires globally aggregated work evidence"
                elif total_work_units is None or total_work_units <= 0:
                    reason = "total work units must be finite and positive"
                elif mean_per_work_unit is None or mean_per_work_unit <= 0:
                    reason = "mean latency per work unit must be finite and positive"
                elif not isinstance(raw_records, list) or len(raw_records) != count:
                    reason = "work-unit comparison requires one raw record per timing sample"
                else:
                    record_work: list[float] = []
                    record_latency: list[float] = []
                    work_steps: list[int] = []
                    for record in raw_records:
                        if not isinstance(record, Mapping):
                            reason = "work-unit profile records must be mappings"
                            break
                        units = number(record.get("work_units"))
                        latency = number(record.get("total_ms"))
                        unit_name = record.get("work_unit_name")
                        if units is None or units <= 0:
                            reason = "each work-unit profile record needs a finite positive work count"
                            break
                        if unit_name != work_unit_name:
                            reason = "work-unit profile records must use the declared unit name"
                            break
                        if record.get("work_unit_scope", "global") != "global":
                            reason = "work-unit profile records must use globally aggregated counts"
                            break
                        if latency is None:
                            reason = "each work-unit profile record needs finite nonnegative latency"
                            break
                        step = record.get("step")
                        if type(step) is not int or step < 0:
                            reason = "work-unit profile records need non-negative integer step IDs"
                            break
                        work_steps.append(step)
                        record_work.append(units)
                        record_latency.append(latency)
                    if reason is None:
                        if work_steps != sorted(set(work_steps)):
                            reason = "work-unit profile record steps must be unique and ordered"
                    if reason is None:
                        try:
                            measured_work = math.fsum(record_work)
                            measured_latency = math.fsum(record_latency)
                            expected_mean = measured_latency / measured_work
                        except OverflowError:
                            reason = "work-unit profile totals must be finite"
                        else:
                            if not math.isclose(
                                total_work_units, measured_work, rel_tol=1e-9, abs_tol=1e-12
                            ):
                                reason = "summary total work units do not match raw profile records"
                            elif not math.isclose(
                                mean_per_work_unit, expected_mean, rel_tol=1e-9, abs_tol=1e-12
                            ):
                                reason = "summary normalized latency does not match raw profile records"
            elif measurement_basis in ("incomplete_work_units", "inconsistent_work_units", "invalid_work_units"):
                reason = f"work-unit evidence is {measurement_basis.removesuffix('_work_units')}"
            elif measurement_basis not in (None, "per_step_latency"):
                reason = f"unsupported measurement_basis: {measurement_basis}"
            elif work_status not in (None, "unavailable"):
                reason = "measurement_basis conflicts with declared work-unit evidence"
            elif isinstance(raw_records, list):
                steps: list[int] = []
                malformed_steps = False
                for record in raw_records:
                    if not isinstance(record, Mapping):
                        malformed_steps = True
                        break
                    step = record.get("step")
                    if type(step) is not int or step < 0:
                        malformed_steps = True
                        break
                    steps.append(step)
                if (
                    malformed_steps
                    or len(steps) != count
                    or steps != sorted(set(steps))
                ):
                    reason = "profile record steps must be unique, ordered and match the timing sample count"
                else:
                    timed_step_ids = tuple(steps)
            configs.append(
                {
                    "mean_total_ms": mean,
                    "comparison_mean_ms": (
                        mean_per_work_unit if measurement_basis == "per_work_unit_latency" else mean
                    ),
                    "p95_total_ms": number(total_stats.get("p95")),
                    "steps": count if type(count) is int and count >= 0 else None,
                    "training_steps": training_steps,
                    "warmup_steps": warmup_steps,
                    "measurement_basis": measurement_basis,
                    "comparison_unit": (
                        f"work unit ({work_unit_name})"
                        if measurement_basis == "per_work_unit_latency"
                        else "step"
                    ),
                    "work_unit_status": work_status,
                    "work_unit_name": work_unit_name,
                    "work_unit_scope": work_unit_scope,
                    "total_work_units": total_work_units,
                    "mean_latency_ms_per_work_unit": mean_per_work_unit,
                    "timed_step_ids": timed_step_ids,
                    "status": status,
                    "eligible": reason is None,
                    "exclusion_reason": reason,
                    "config": report.get("config"),
                    "execution_error": report.get("execution_error"),
                    "profiling_error": report.get("profiling_error"),
                    "bottleneck_count": len(report.get("bottlenecks", [])),
                }
            )

        eligible = [i for i, config in enumerate(configs) if config["eligible"]]
        basis_candidates = [
            index
            for index, config in enumerate(configs)
            if (
                config["status"] in ("completed", "goal_reached", "max_steps_reached", "stopped")
                and config["mean_total_ms"] is not None
                and config["mean_total_ms"] > 0
                and type(config["steps"]) is int
                and config["steps"] > 0
                and (
                    config["eligible"]
                    or (
                        isinstance(config["exclusion_reason"], str)
                        and config["exclusion_reason"].startswith("unsupported measurement_basis:")
                    )
                )
            )
        ]
        if len(basis_candidates) > 1:
            bases = [configs[index]["measurement_basis"] for index in basis_candidates]
            if any(base is None for base in bases) or len(set(bases)) != 1:
                basis_mismatch_reason = "benchmark candidates require equal measurement bases"
                for index in basis_candidates:
                    configs[index]["eligible"] = False
                    configs[index]["exclusion_reason"] = basis_mismatch_reason
                eligible = [i for i, config in enumerate(configs) if config["eligible"]]

        if len(eligible) > 1:
            bases = [configs[index]["measurement_basis"] for index in eligible]
            mismatch_reason: str | None = None
            if any(base is None for base in bases) or len(set(bases)) != 1:
                mismatch_reason = "benchmark candidates require equal known measurement bases"
            elif bases[0] == "per_work_unit_latency":
                for key, description in (
                    ("warmup_steps", "equal known warmup-step counts"),
                    ("work_unit_name", "the same work-unit name"),
                    ("work_unit_scope", "globally aggregated work evidence"),
                ):
                    values = [configs[index][key] for index in eligible]
                    if any(value is None for value in values) or len(set(values)) != 1:
                        mismatch_reason = f"work-unit candidates require {description}"
                        break
                if mismatch_reason is None:
                    totals = [configs[index]["total_work_units"] for index in eligible]
                    reference = totals[0]
                    if any(
                        value is None
                        or reference is None
                        or not math.isclose(value, reference, rel_tol=1e-9, abs_tol=1e-12)
                        for value in totals[1:]
                    ):
                        mismatch_reason = "work-unit candidates require equal total measured work"
            else:
                comparison_dimensions = (
                    ("training_steps", "equal or known training-step budgets"),
                    ("warmup_steps", "equal or known warmup-step counts"),
                    ("steps", "equal timing sample counts"),
                    ("timed_step_ids", "matching measured step IDs"),
                )
                for key, description in comparison_dimensions:
                    values = [configs[index][key] for index in eligible]
                    if any(value is None for value in values) or len(set(values)) != 1:
                        mismatch_reason = f"benchmark candidates require {description}"
                        break
            if mismatch_reason is not None:
                for index in eligible:
                    configs[index]["eligible"] = False
                    configs[index]["exclusion_reason"] = mismatch_reason
                eligible = []

        if not eligible:
            return {
                "configs": configs,
                "summary": {},
                "winner": None,
                "recommendations": [],
            }

        sorted_indices = sorted(eligible, key=lambda i: configs[i]["comparison_mean_ms"])
        best_index = sorted_indices[0]
        worst_index = sorted_indices[-1]

        best_mean = configs[best_index]["comparison_mean_ms"]
        worst_mean = configs[worst_index]["comparison_mean_ms"]
        ratio = worst_mean / best_mean
        speedup_ratio = ratio if math.isfinite(ratio) else None

        winner_report = reports[best_index]
        recommendations = winner_report.get("recommendations", [])

        return {
            "configs": configs,
            "summary": {
                "best_index": best_index,
                "worst_index": worst_index,
                "speedup_ratio": speedup_ratio,
                "measurement_basis": configs[best_index]["measurement_basis"],
                "comparison_unit": configs[best_index]["comparison_unit"],
            },
            "winner": best_index,
            "recommendations": recommendations,
        }
