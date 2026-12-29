"""Bottleneck analysis and optimization recommendations for WeTrain runtime."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Any


class BottleneckSeverity(str, Enum):
    """Severity level of a detected bottleneck."""

    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    INFO = "info"


@dataclass
class Bottleneck:
    """A detected performance bottleneck with recommendation."""

    category: str
    severity: BottleneckSeverity
    message: str
    recommendation: str
    metric: str
    value: float
    threshold: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "category": self.category,
            "severity": self.severity.value,
            "message": self.message,
            "recommendation": self.recommendation,
            "metric": self.metric,
            "value": self.value,
            "threshold": self.threshold,
        }


class BottleneckAnalyzer:
    """Analyze step profiling records to find bottlenecks and suggest optimizations."""

    # Thresholds (fraction of total step time)
    DATA_LOADING_THRESHOLD = 0.30
    FORWARD_THRESHOLD = 0.50
    BACKWARD_THRESHOLD = 0.50
    OPTIMIZER_THRESHOLD = 0.30
    METRIC_COLLECTION_THRESHOLD = 0.10
    TREND_SLOPE_THRESHOLD_MS = 0.01  # per step

    def __init__(self) -> None:
        self.bottlenecks: list[Bottleneck] = []

    def analyze(self, records: list[dict[str, Any]]) -> list[Bottleneck]:
        """Analyze records and return detected bottlenecks."""
        self.bottlenecks = []
        if not records:
            return self.bottlenecks

        self._check_data_loading(records)
        self._check_forward(records)
        self._check_backward(records)
        self._check_optimizer(records)
        self._check_metric_collection(records)
        self._check_trend(records)
        self._check_variance(records)
        self._check_gpu_utilization(records)

        # Sort by severity
        severity_order = {
            BottleneckSeverity.CRITICAL: 0,
            BottleneckSeverity.HIGH: 1,
            BottleneckSeverity.MEDIUM: 2,
            BottleneckSeverity.LOW: 3,
            BottleneckSeverity.INFO: 4,
        }
        self.bottlenecks.sort(key=lambda b: severity_order[b.severity])
        return self.bottlenecks

    def _mean_total(self, records: list[dict[str, Any]]) -> float:
        totals = [float(r["total_ms"]) for r in records]
        return sum(totals) / len(totals) if totals else 0.0

    def _mean_stage(self, records: list[dict[str, Any]], stage: str) -> float:
        values = [float(r.get(stage, 0.0)) for r in records]
        return sum(values) / len(values) if values else 0.0

    def _check_data_loading(self, records: list[dict[str, Any]]) -> None:
        mean_total = self._mean_total(records)
        if mean_total <= 0:
            return
        mean_data = self._mean_stage(records, "data_loading_ms")
        ratio = mean_data / mean_total
        if ratio > self.DATA_LOADING_THRESHOLD:
            self.bottlenecks.append(
                Bottleneck(
                    category="data_loading",
                    severity=BottleneckSeverity.HIGH,
                    message=f"Data loading takes {ratio:.1%} of step time (avg {mean_data:.2f}ms).",
                    recommendation="Consider increasing num_workers in DataLoader, using prefetch, or pinning memory.",
                    metric="data_loading_ratio",
                    value=ratio,
                    threshold=self.DATA_LOADING_THRESHOLD,
                )
            )
        elif ratio > 0.15:
            self.bottlenecks.append(
                Bottleneck(
                    category="data_loading",
                    severity=BottleneckSeverity.LOW,
                    message=f"Data loading takes {ratio:.1%} of step time (avg {mean_data:.2f}ms).",
                    recommendation="Consider tuning DataLoader workers if you need more throughput.",
                    metric="data_loading_ratio",
                    value=ratio,
                    threshold=0.15,
                )
            )

    def _check_forward(self, records: list[dict[str, Any]]) -> None:
        mean_total = self._mean_total(records)
        if mean_total <= 0:
            return
        mean_forward = self._mean_stage(records, "forward_ms")
        ratio = mean_forward / mean_total
        if ratio > self.FORWARD_THRESHOLD:
            self.bottlenecks.append(
                Bottleneck(
                    category="forward",
                    severity=BottleneckSeverity.CRITICAL,
                    message=f"Forward pass dominates step time at {ratio:.1%} (avg {mean_forward:.2f}ms).",
                    recommendation="Try torch.compile, model pruning, or reduce model complexity. Consider AMP (fp16/bf16).",
                    metric="forward_ratio",
                    value=ratio,
                    threshold=self.FORWARD_THRESHOLD,
                )
            )

    def _check_backward(self, records: list[dict[str, Any]]) -> None:
        mean_total = self._mean_total(records)
        if mean_total <= 0:
            return
        mean_backward = self._mean_stage(records, "backward_ms")
        ratio = mean_backward / mean_total
        if ratio > self.BACKWARD_THRESHOLD:
            self.bottlenecks.append(
                Bottleneck(
                    category="backward",
                    severity=BottleneckSeverity.CRITICAL,
                    message=f"Backward pass dominates step time at {ratio:.1%} (avg {mean_backward:.2f}ms).",
                    recommendation="Consider gradient checkpointing (trading compute for memory) or reduce model size.",
                    metric="backward_ratio",
                    value=ratio,
                    threshold=self.BACKWARD_THRESHOLD,
                )
            )

    def _check_optimizer(self, records: list[dict[str, Any]]) -> None:
        mean_total = self._mean_total(records)
        if mean_total <= 0:
            return
        mean_opt = self._mean_stage(records, "optimizer_ms")
        ratio = mean_opt / mean_total
        if ratio > self.OPTIMIZER_THRESHOLD:
            self.bottlenecks.append(
                Bottleneck(
                    category="optimizer",
                    severity=BottleneckSeverity.MEDIUM,
                    message=f"Optimizer step takes {ratio:.1%} of step time (avg {mean_opt:.2f}ms).",
                    recommendation="Consider fused optimizers (e.g., AdamW fused) or reduce parameter count.",
                    metric="optimizer_ratio",
                    value=ratio,
                    threshold=self.OPTIMIZER_THRESHOLD,
                )
            )

    def _check_metric_collection(self, records: list[dict[str, Any]]) -> None:
        mean_total = self._mean_total(records)
        if mean_total <= 0:
            return
        mean_metric = self._mean_stage(records, "metric_collection_ms")
        ratio = mean_metric / mean_total
        if ratio > self.METRIC_COLLECTION_THRESHOLD:
            self.bottlenecks.append(
                Bottleneck(
                    category="metric_collection",
                    severity=BottleneckSeverity.LOW,
                    message=f"Metric collection overhead is {ratio:.1%} (avg {mean_metric:.2f}ms).",
                    recommendation="Reduce metric granularity or use async collection. Consider disabling non-essential metrics.",
                    metric="metric_collection_ratio",
                    value=ratio,
                    threshold=self.METRIC_COLLECTION_THRESHOLD,
                )
            )

    def _check_trend(self, records: list[dict[str, Any]]) -> None:
        if len(records) < 20:
            return
        totals = [float(r["total_ms"]) for r in records]
        n = len(totals)
        mean_x = (n - 1) / 2.0
        mean_y = sum(totals) / n
        denom = sum((i - mean_x) ** 2 for i in range(n))
        slope = sum((i - mean_x) * (y - mean_y) for i, y in enumerate(totals)) / denom if denom > 0 else 0.0
        if slope > self.TREND_SLOPE_THRESHOLD_MS:
            self.bottlenecks.append(
                Bottleneck(
                    category="memory_leak",
                    severity=BottleneckSeverity.MEDIUM,
                    message=f"Step latency is increasing by {slope:.4f}ms per step, suggesting possible memory leak or slowdown.",
                    recommendation="Check for memory leaks (e.g., detached tensors accumulating). Consider periodic garbage collection.",
                    metric="total_ms_slope",
                    value=slope,
                    threshold=self.TREND_SLOPE_THRESHOLD_MS,
                )
            )

    def _check_variance(self, records: list[dict[str, Any]]) -> None:
        totals = [float(r["total_ms"]) for r in records]
        if len(totals) < 10:
            return
        mean = sum(totals) / len(totals)
        variance = sum((x - mean) ** 2 for x in totals) / len(totals)
        std = math.sqrt(variance)
        cv = std / mean if mean > 0 else 0.0
        if cv > 0.5:
            self.bottlenecks.append(
                Bottleneck(
                    category="variance",
                    severity=BottleneckSeverity.LOW,
                    message=f"High step latency variance (CV={cv:.2f}). Some steps are much slower than others.",
                    recommendation="Investigate non-deterministic operations. Check data loading consistency and GPU availability.",
                    metric="latency_cv",
                    value=cv,
                    threshold=0.5,
                )
            )

    def _check_gpu_utilization(self, records: list[dict[str, Any]]) -> None:
        """Check if GPU is underutilized based on throughput."""
        throughputs = [float(r.get("throughput_samples_per_sec", 0.0)) for r in records]
        positive = [t for t in throughputs if t > 0]
        if not positive:
            return
        avg_throughput = sum(positive) / len(positive)
        # Very low throughput on GPU suggests underutilization
        if avg_throughput < 100.0:  # heuristic threshold
            # Only flag if device is cuda (we can't know from records alone, but we can infer)
            self.bottlenecks.append(
                Bottleneck(
                    category="gpu_utilization",
                    severity=BottleneckSeverity.INFO,
                    message=f"Average throughput ({avg_throughput:.1f} samples/sec) may indicate GPU underutilization.",
                    recommendation="Increase batch size or use larger model to improve GPU utilization. Consider using torch.compile.",
                    metric="avg_throughput",
                    value=avg_throughput,
                    threshold=100.0,
                )
            )
