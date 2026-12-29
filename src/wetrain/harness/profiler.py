"""Step-level profiler for collecting and aggregating training performance data."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any


def _percentile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = (len(sorted_vals) - 1) * (q / 100.0)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return sorted_vals[lo]
    frac = pos - lo
    return sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo])


@dataclass
class StepProfileRecord:
    """Single-step profiling record with latency breakdown."""

    step: int
    total_ms: float
    data_loading_ms: float = 0.0
    forward_ms: float = 0.0
    backward_ms: float = 0.0
    optimizer_ms: float = 0.0
    metric_collection_ms: float = 0.0
    work_units: float | None = None
    work_unit_name: str | None = None
    work_unit_scope: str | None = None

    @classmethod
    def from_diagnostics(cls, step: int, diagnostics: dict[str, Any]) -> StepProfileRecord:
        """Build a record from state diagnostics dict."""
        breakdown = diagnostics.get("latency_breakdown", {})
        if not isinstance(breakdown, Mapping):
            raise ValueError("latency_breakdown must be a mapping")

        def latency(name: str, value: Any) -> float:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} must be a finite nonnegative number")
            try:
                number = float(value)
            except (OverflowError, ValueError) as exc:
                raise ValueError(f"{name} must be a finite nonnegative number") from exc
            if not math.isfinite(number) or number < 0:
                raise ValueError(f"{name} must be a finite nonnegative number")
            return number

        work_source = {**breakdown, **diagnostics}
        has_work_units = "work_units" in work_source
        has_work_unit_name = "work_unit_name" in work_source
        if has_work_units != has_work_unit_name:
            raise ValueError("work_units and work_unit_name must be supplied together")
        if "work_unit_scope" in work_source and not has_work_units:
            raise ValueError("work_unit_scope requires work_units and work_unit_name")
        work_units: float | None = None
        work_unit_name: str | None = None
        work_unit_scope: str | None = None
        if has_work_units:
            raw_work_units = work_source["work_units"]
            if isinstance(raw_work_units, bool) or not isinstance(raw_work_units, (int, float)):
                raise ValueError("work_units must be a finite positive number")
            try:
                work_units = float(raw_work_units)
            except (OverflowError, ValueError) as exc:
                raise ValueError("work_units must be a finite positive number") from exc
            if not math.isfinite(work_units) or work_units <= 0:
                raise ValueError("work_units must be a finite positive number")
            raw_name = work_source["work_unit_name"]
            if not isinstance(raw_name, str) or not raw_name.strip():
                raise ValueError("work_unit_name must be a non-empty string")
            work_unit_name = raw_name.strip()
            raw_scope = work_source.get("work_unit_scope", "global")
            if not isinstance(raw_scope, str) or raw_scope not in {"global", "rank_local"}:
                raise ValueError("work_unit_scope must be 'global' or 'rank_local'")
            work_unit_scope = raw_scope

        return cls(
            step=step,
            total_ms=latency("total_ms", breakdown.get("total_ms", diagnostics.get("step_latency_ms"))),
            data_loading_ms=latency("data_loading_ms", breakdown.get("data_loading_ms", 0.0)),
            forward_ms=latency("forward_ms", breakdown.get("forward_ms", 0.0)),
            backward_ms=latency("backward_ms", breakdown.get("backward_ms", 0.0)),
            optimizer_ms=latency("optimizer_ms", breakdown.get("optimizer_ms", 0.0)),
            metric_collection_ms=latency("metric_collection_ms", breakdown.get("metric_collection_ms", 0.0)),
            work_units=work_units,
            work_unit_name=work_unit_name,
            work_unit_scope=work_unit_scope,
        )


@dataclass
class StepProfiler:
    """Collect and aggregate step-level profiling data."""

    records: list[StepProfileRecord] = field(default_factory=list)
    rejected_samples: list[dict[str, Any]] = field(default_factory=list)

    def discard_warmup(self, warmup_steps: int) -> None:
        """Remove measured and rejected samples in the configured warmup steps."""
        if type(warmup_steps) is not int or warmup_steps < 0:
            raise ValueError("warmup_steps must be a non-negative integer")
        if warmup_steps == 0:
            return
        self.records[:] = [record for record in self.records if record.step > warmup_steps]
        self.rejected_samples[:] = [
            sample
            for sample in self.rejected_samples
            if type(sample.get("step")) is not int or sample["step"] > warmup_steps
        ]

    def record(self, step: int, diagnostics: dict[str, Any]) -> None:
        """Record a single step from its diagnostics."""
        try:
            record = StepProfileRecord.from_diagnostics(step, diagnostics)
        except ValueError as exc:
            self.rejected_samples.append({"step": step, "reason": str(exc)})
            return
        self.records.append(record)

    def summary(self) -> dict[str, Any]:
        """Return aggregated statistics per stage."""
        if not self.records:
            return {}

        def _stats(values: list[float]) -> dict[str, float]:
            vals = [float(v) for v in values]
            n = len(vals)
            mean = sum(vals) / n
            std = math.sqrt(sum((v - mean) ** 2 for v in vals) / n)
            sorted_vals = sorted(vals)
            return {
                "mean": mean,
                "std": std,
                "min": sorted_vals[0],
                "max": sorted_vals[-1],
                "p50": _percentile(sorted_vals, 50),
                "p95": _percentile(sorted_vals, 95),
                "p99": _percentile(sorted_vals, 99),
            }

        result: dict[str, Any] = {"count": len(self.records)}
        for attr in [
            "total_ms",
            "data_loading_ms",
            "forward_ms",
            "backward_ms",
            "optimizer_ms",
            "metric_collection_ms",
        ]:
            values = [getattr(r, attr) for r in self.records]
            result[attr] = _stats(values)
        with_work = [record for record in self.records if record.work_units is not None]
        if not with_work:
            work_status = "unavailable"
        elif len(with_work) != len(self.records):
            work_status = "incomplete"
        elif len({record.work_unit_name for record in with_work}) != 1:
            work_status = "inconsistent"
        elif len({record.work_unit_scope for record in with_work}) != 1:
            work_status = "inconsistent"
        elif with_work[0].work_unit_scope != "global":
            work_status = "invalid"
        else:
            work_status = "complete"

        work_summary: dict[str, Any] = {
            "status": work_status,
            "unit_name": None,
            "scope": None,
            "total_work_units": None,
            "mean_latency_ms_per_work_unit": None,
        }
        if work_status == "complete":
            try:
                total_work_units = math.fsum(record.work_units or 0.0 for record in with_work)
                total_latency_ms = math.fsum(record.total_ms for record in with_work)
                normalized_latency = total_latency_ms / total_work_units
            except OverflowError:
                work_summary["status"] = "invalid"
            else:
                if math.isfinite(total_work_units) and math.isfinite(normalized_latency):
                    work_summary.update(
                        {
                            "unit_name": with_work[0].work_unit_name,
                            "scope": with_work[0].work_unit_scope,
                            "total_work_units": total_work_units,
                            "mean_latency_ms_per_work_unit": normalized_latency,
                        }
                    )
                else:
                    work_summary["status"] = "invalid"
        result["work_units"] = work_summary
        return result

    def to_records(self) -> list[dict[str, Any]]:
        """Return all raw records as plain dicts."""
        records: list[dict[str, Any]] = []
        for r in self.records:
            record: dict[str, Any] = {
                "step": r.step,
                "total_ms": r.total_ms,
                "data_loading_ms": r.data_loading_ms,
                "forward_ms": r.forward_ms,
                "backward_ms": r.backward_ms,
                "optimizer_ms": r.optimizer_ms,
                "metric_collection_ms": r.metric_collection_ms,
            }
            if r.work_units is not None:
                record["work_units"] = r.work_units
                record["work_unit_name"] = r.work_unit_name
                record["work_unit_scope"] = r.work_unit_scope
            records.append(record)
        return records

    def slowest_steps(self, n: int = 5) -> list[dict[str, Any]]:
        """Return the N slowest steps by total_ms."""
        sorted_records = sorted(self.records, key=lambda r: r.total_ms, reverse=True)
        slowest: list[dict[str, Any]] = []
        for r in sorted_records[:n]:
            record: dict[str, Any] = {
                "step": r.step,
                "total_ms": r.total_ms,
                "data_loading_ms": r.data_loading_ms,
                "forward_ms": r.forward_ms,
                "backward_ms": r.backward_ms,
                "optimizer_ms": r.optimizer_ms,
                "metric_collection_ms": r.metric_collection_ms,
            }
            if r.work_units is not None:
                record["work_units"] = r.work_units
                record["work_unit_name"] = r.work_unit_name
                record["work_unit_scope"] = r.work_unit_scope
            slowest.append(record)
        return slowest

    def trend(self, window: int = 10) -> dict[str, Any]:
        """Return whether latency is trending up (possible memory leak or slowdown)."""
        if len(self.records) < window * 2:
            return {"sufficient_data": False, "total_ms_slope": 0.0}
        totals = [float(r.total_ms) for r in self.records]
        n = len(totals)
        mean_x = (n - 1) / 2.0
        mean_y = sum(totals) / n
        denom = sum((i - mean_x) ** 2 for i in range(n))
        slope = sum((i - mean_x) * (y - mean_y) for i, y in enumerate(totals)) / denom if denom > 0 else 0.0
        return {"sufficient_data": True, "total_ms_slope": slope}
