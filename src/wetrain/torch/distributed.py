from __future__ import annotations

from dataclasses import dataclass, field
from multiprocessing import get_context
from os import close
from pathlib import Path
from queue import Empty
from tempfile import mkstemp
from time import monotonic
from typing import TYPE_CHECKING, Any

from ..core.execution import ExecutionConfig
from ..ops.specs import TorchAgentSpec, TorchExecutionSpec

if TYPE_CHECKING:
    from .torch_agent_spec import TorchAgentCodecRegistry
    from .torch_dataset_codec import TorchDatasetCodecRegistry
    from .torch_loss_codec import TorchLossCodecRegistry
    from .torch_model_codec import TorchModelCodecRegistry
    from .torch_optimizer_codec import TorchOptimizerCodecRegistry
    from .torch_scheduler_codec import TorchSchedulerCodecRegistry
else:
    TorchAgentCodecRegistry = Any
    TorchDatasetCodecRegistry = Any
    TorchLossCodecRegistry = Any
    TorchModelCodecRegistry = Any
    TorchOptimizerCodecRegistry = Any
    TorchSchedulerCodecRegistry = Any


@dataclass(slots=True)
class DistributedAggregationConfig:
    """Configuration for distributed metric aggregation behavior."""

    divergence_threshold: float = 0.0
    """If stddev/abs(mean) exceeds this ratio, flag the metric as diverged.

    A value of 0.0 disables divergence detection.
    """

    include_per_rank: bool = False
    """Whether to include per-rank metric breakdowns in the result."""

    histogram_bins: int = 0
    """If > 0, produce histogram buckets for each metric with this many bins."""


@dataclass(slots=True)
class MetricDivergence:
    """Records a divergence between rank metrics."""

    metric: str
    stddev: float
    mean: float
    ratio: float
    threshold: float

    @property
    def diverged(self) -> bool:
        return abs(self.mean) > 1e-12 and self.ratio > self.threshold


@dataclass(slots=True)
class RankResult:
    rank: int
    status: str
    state: dict[str, Any]
    graph: dict[str, Any]
    timeline: list[str]
    error: str | None = None


@dataclass(slots=True)
class DistributedRunResult:
    requested_world_size: int
    completed_ranks: list[RankResult]
    aggregated_metrics: dict[str, dict[str, float]]
    divergences: list[MetricDivergence] = field(default_factory=list)
    per_rank_metrics: dict[int, dict[str, float]] = field(default_factory=dict)
    histograms: dict[str, list[dict[str, Any]]] = field(default_factory=dict)

    @property
    def success(self) -> bool:
        return len(self.completed_ranks) == self.requested_world_size and all(
            item.error is None for item in self.completed_ranks
        )

    def metric(self, name: str) -> dict[str, float] | None:
        return self.aggregated_metrics.get(name)

    def diverged_metrics(self) -> list[MetricDivergence]:
        """Return only the metrics that diverged beyond threshold."""
        return [d for d in self.divergences if d.diverged]


def _aggregate_metrics(results: list[RankResult]) -> dict[str, dict[str, float]]:
    """Aggregate metrics across ranks with rich statistics.

    For each metric, computes mean, min, max, count, stddev, and
    percentiles (p50, p90, p99). Also detects divergence between
    ranks by checking if stddev exceeds a configurable threshold.
    """
    buckets: dict[str, list[float]] = {}
    for item in results:
        if item.error is not None:
            continue
        metrics = item.state.get("metrics", {})
        if not isinstance(metrics, dict):
            continue
        for name, value in metrics.items():
            if isinstance(value, (int, float)):
                buckets.setdefault(name, []).append(float(value))

    aggregated: dict[str, dict[str, float]] = {}
    for name, values in buckets.items():
        if not values:
            continue
        n = len(values)
        mean = sum(values) / n
        variance = sum((v - mean) ** 2 for v in values) / n if n > 1 else 0.0
        stddev = variance ** 0.5
        sorted_vals = sorted(values)
        aggregated[name] = {
            "mean": mean,
            "min": min(values),
            "max": max(values),
            "count": float(n),
            "stddev": stddev,
            "p50": _percentile(sorted_vals, 50),
            "p90": _percentile(sorted_vals, 90),
            "p99": _percentile(sorted_vals, 99),
        }
    return aggregated


def _percentile(sorted_vals: list[float], pct: int) -> float:
    """Compute the pct-th percentile from a sorted list."""
    if not sorted_vals:
        return 0.0
    n = len(sorted_vals)
    idx = (pct / 100.0) * (n - 1)
    lower = int(idx)
    upper = lower + 1
    if upper >= n:
        return sorted_vals[-1]
    frac = idx - lower
    return sorted_vals[lower] * (1.0 - frac) + sorted_vals[upper] * frac


def _detect_divergences(
    aggregated: dict[str, dict[str, float]],
    threshold: float,
) -> list[MetricDivergence]:
    """Detect metrics whose cross-rank stddev exceeds the threshold ratio."""
    if threshold <= 0.0:
        return []
    divergences: list[MetricDivergence] = []
    for name, stats in aggregated.items():
        mean = stats.get("mean", 0.0)
        stddev = stats.get("stddev", 0.0)
        if abs(mean) < 1e-12:
            continue
        ratio = stddev / abs(mean)
        div = MetricDivergence(metric=name, stddev=stddev, mean=mean, ratio=ratio, threshold=threshold)
        if div.diverged:
            divergences.append(div)
    return divergences


def _compute_histograms(
    results: list[RankResult],
    bins: int,
) -> dict[str, list[dict[str, Any]]]:
    """Compute histogram buckets for each metric across ranks."""
    buckets: dict[str, list[float]] = {}
    for item in results:
        if item.error is not None:
            continue
        metrics = item.state.get("metrics", {})
        if not isinstance(metrics, dict):
            continue
        for name, value in metrics.items():
            if isinstance(value, (int, float)):
                buckets.setdefault(name, []).append(float(value))

    histograms: dict[str, list[dict[str, Any]]] = {}
    for name, values in buckets.items():
        if not values or bins <= 0:
            continue
        vmin = min(values)
        vmax = max(values)
        width = (vmax - vmin) / bins if vmax > vmin else 1.0
        bucket_list: list[dict[str, Any]] = []
        for i in range(bins):
            lo = vmin + i * width
            hi = lo + width
            count = sum(1 for v in values if lo <= v < hi) if i < bins - 1 else sum(1 for v in values if lo <= v <= hi)
            bucket_list.append({"low": lo, "high": hi, "count": count})
        histograms[name] = bucket_list
    return histograms


def _worker_main(
    rank: int,
    world_size: int,
    payload: dict[str, Any],
    queue: Any,
    agent_codecs: TorchAgentCodecRegistry | None,
    model_codecs: TorchModelCodecRegistry | None,
    optimizer_codecs: TorchOptimizerCodecRegistry | None,
    scheduler_codecs: TorchSchedulerCodecRegistry | None,
    loss_codecs: TorchLossCodecRegistry | None,
    dataset_codecs: TorchDatasetCodecRegistry | None,
) -> None:
    try:
        import os

        from ..ops.spec_runner import run_spec

        spec = TorchExecutionSpec.from_dict(payload)
        init_method = spec.execution.init_method
        if init_method == "env://" or (isinstance(init_method, str) and init_method.startswith("env://")):
            # Torchrun-compatible env rendezvous for multi-process local runs.
            os.environ["MASTER_ADDR"] = str(payload.get("_master_addr", "127.0.0.1"))
            os.environ["MASTER_PORT"] = str(payload["_master_port"])
            os.environ["RANK"] = str(rank)
            os.environ["WORLD_SIZE"] = str(world_size)
            os.environ["LOCAL_RANK"] = str(rank)
        execution = ExecutionConfig(
            backend=spec.execution.backend,
            mode=spec.execution.mode,
            world_size=world_size,
            rank=rank,
            init_method=spec.execution.init_method,
            ddp_backend=spec.execution.ddp_backend,
            sync_metrics=spec.execution.sync_metrics,
            strict_distributed=bool(getattr(spec.execution, "strict_distributed", False)),
            fsdp_config=spec.execution.fsdp_config,
            deepspeed_zero_config=spec.execution.deepspeed_zero_config,
            gradient_checkpointing=spec.execution.gradient_checkpointing,
        )
        result = run_spec(
            spec,
            execution=execution,
            rank_suffix=f"rank{rank}",
            agent_codecs=agent_codecs,
            model_codecs=model_codecs,
            optimizer_codecs=optimizer_codecs,
            scheduler_codecs=scheduler_codecs,
            loss_codecs=loss_codecs,
            dataset_codecs=dataset_codecs,
        )
        queue.put(
            RankResult(
                rank=rank,
                status=result.state.status,
                state=result.state.to_dict(),
                graph=result.graph.snapshot(),
                timeline=result.events.timeline(),
            )
        )
    except Exception as exc:  # noqa: BLE001
        queue.put(
            RankResult(
                rank=rank,
                status="failed",
                state={},
                graph={},
                timeline=[],
                error=repr(exc),
            )
        )


def _allocate_master_port() -> int:
    """Pick an ephemeral localhost TCP port for env:// rendezvous."""
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def run_distributed_spec(
    spec: TorchExecutionSpec,
    *,
    timeout_seconds: float = 120.0,
    aggregation_config: DistributedAggregationConfig | None = None,
    agent_codecs: TorchAgentCodecRegistry | None = None,
    model_codecs: TorchModelCodecRegistry | None = None,
    optimizer_codecs: TorchOptimizerCodecRegistry | None = None,
    scheduler_codecs: TorchSchedulerCodecRegistry | None = None,
    loss_codecs: TorchLossCodecRegistry | None = None,
    dataset_codecs: TorchDatasetCodecRegistry | None = None,
) -> DistributedRunResult:
    if spec.execution.mode != "ddp" or spec.execution.world_size <= 1:
        raise ValueError("Distributed spec runner requires ddp mode with world_size > 1.")

    # The metrics/result types in this module are framework-neutral. Load the
    # Torch spec codecs only when the caller asks to launch a Torch run.
    from .torch_agent_spec import build_agent_from_spec, required_agent_codec_ids
    from .torch_dataset_codec import required_dataset_codec_ids, validate_dataset_spec_codec
    from .torch_loss_codec import required_loss_codec_ids, validate_loss_spec_codec
    from .torch_model_codec import required_model_codec_ids, validate_model_spec_codecs
    from .torch_optimizer_codec import required_optimizer_codec_ids, validate_optimizer_spec_codec
    from .torch_scheduler_codec import required_scheduler_codec_ids, validate_scheduler_spec_codec

    # Validate the reconstructible control plane before launching any workers.
    # This prevents malformed or unsupported Agent specs from failing only
    # after a distributed process group has been created on each rank.
    if not isinstance(spec.agents, list):
        raise TypeError("TorchExecutionSpec.agents must be a list")
    for agent_spec in spec.agents:
        if not isinstance(agent_spec, TorchAgentSpec):
            raise TypeError("TorchExecutionSpec.agents entries must be TorchAgentSpec objects")
        build_agent_from_spec(agent_spec, agent_codecs=agent_codecs)
    codec_ids = required_agent_codec_ids(spec.agents)
    worker_codecs = agent_codecs.worker_subset(codec_ids) if codec_ids and agent_codecs is not None else None
    from ..ops.spec_runner import (
        DATASET_BUILDERS,
        LOSS_BUILDERS,
        MODULE_BUILDERS,
        OPTIMIZER_BUILDERS,
        SCHEDULER_BUILDERS,
        SEQUENTIAL_MODULE_TYPE,
        build_loss_from_spec,
    )

    validate_model_spec_codecs(
        spec.model,
        model_codecs=model_codecs,
        builtin_types=set(MODULE_BUILDERS) | {SEQUENTIAL_MODULE_TYPE},
    )
    validate_optimizer_spec_codec(
        spec.optimizer,
        optimizer_codecs=optimizer_codecs,
        builtin_types=set(OPTIMIZER_BUILDERS),
    )
    optimizer_codec_ids = required_optimizer_codec_ids(spec.optimizer)
    worker_optimizer_codecs = (
        optimizer_codecs.worker_subset(optimizer_codec_ids)
        if optimizer_codec_ids and optimizer_codecs is not None
        else None
    )
    validate_scheduler_spec_codec(
        spec.scheduler,
        scheduler_codecs=scheduler_codecs,
        builtin_types=set(SCHEDULER_BUILDERS),
    )
    scheduler_codec_ids = required_scheduler_codec_ids(spec.scheduler)
    worker_scheduler_codecs = (
        scheduler_codecs.worker_subset(scheduler_codec_ids)
        if scheduler_codec_ids and scheduler_codecs is not None
        else None
    )
    model_codec_ids = required_model_codec_ids(spec.model)
    worker_model_codecs = (
        model_codecs.worker_subset(model_codec_ids) if model_codec_ids and model_codecs is not None else None
    )
    validate_loss_spec_codec(
        spec.loss,
        loss_codecs=loss_codecs,
        builtin_types=set(LOSS_BUILDERS),
    )
    loss_codec_ids = required_loss_codec_ids(spec.loss)
    worker_loss_codecs = (
        loss_codecs.worker_subset(loss_codec_ids) if loss_codec_ids and loss_codecs is not None else None
    )
    # Build and load the criterion once in the parent as part of preflight so
    # constructor drift or incompatible loss state fails before process-group init.
    build_loss_from_spec(spec, loss_codecs=loss_codecs)
    validate_dataset_spec_codec(
        spec.dataset,
        dataset_codecs=dataset_codecs,
        builtin_types=set(DATASET_BUILDERS),
    )
    dataset_codec_ids = required_dataset_codec_ids(spec.dataset)
    worker_dataset_codecs = (
        dataset_codecs.worker_subset(dataset_codec_ids)
        if dataset_codec_ids and dataset_codecs is not None
        else None
    )
    if spec.intervention_policy is not None:
        from ..governance import InterventionPolicy

        if not isinstance(spec.intervention_policy, InterventionPolicy):
            raise TypeError("TorchExecutionSpec.intervention_policy must be an InterventionPolicy")
        spec.intervention_policy.validate()
    if spec.rollback_policy is not None:
        from ..governance.rollback import RollbackPolicy

        if not isinstance(spec.rollback_policy, RollbackPolicy):
            raise TypeError("TorchExecutionSpec.rollback_policy must be a RollbackPolicy")
        spec.rollback_policy.validate()

    agg_config = aggregation_config or DistributedAggregationConfig()
    ctx = get_context("spawn")
    queue = ctx.Queue()
    init_file: Path | None = None
    payload = spec.to_dict()
    world_size = int(payload["execution"]["world_size"])
    init_method = payload["execution"].get("init_method")
    if init_method is None:
        fd, path = mkstemp(prefix="wetrain-ddp-multiprocess-", suffix=".init")
        close(fd)
        init_file = Path(path)
        init_file.unlink(missing_ok=True)
        init_file.touch()
        payload["execution"]["init_method"] = f"file://{init_file}"
    elif init_method == "env://" or (isinstance(init_method, str) and init_method.startswith("env://")):
        payload["_master_addr"] = "127.0.0.1"
        payload["_master_port"] = _allocate_master_port()
    processes = [
        ctx.Process(
            target=_worker_main,
            args=(
                rank,
                world_size,
                payload,
                queue,
                worker_codecs,
                worker_model_codecs,
                worker_optimizer_codecs,
                worker_scheduler_codecs,
                worker_loss_codecs,
                worker_dataset_codecs,
            ),
        )
        for rank in range(world_size)
    ]
    for process in processes:
        process.start()

    results: list[RankResult] = []
    deadline = monotonic() + timeout_seconds
    try:
        while len(results) < world_size and monotonic() < deadline:
            remaining = max(0.1, min(1.0, deadline - monotonic()))
            try:
                item = queue.get(timeout=remaining)
            except Empty:
                if all(process.exitcode is not None for process in processes):
                    break
                continue
            results.append(item)
    finally:
        for process in processes:
            process.join(timeout=5)
            if process.is_alive():
                process.terminate()
                process.join(timeout=2)
        if init_file is not None:
            init_file.unlink(missing_ok=True)

    received_ranks = {item.rank for item in results}
    for rank, process in enumerate(processes):
        if rank in received_ranks:
            continue
        if process.exitcode is None:
            error = "worker timed out before returning result"
        else:
            error = f"worker exited without returning result (exitcode={process.exitcode})"
        results.append(
            RankResult(
                rank=rank,
                status="failed",
                state={},
                graph={},
                timeline=[],
                error=error,
            )
        )

    results.sort(key=lambda item: item.rank)
    aggregated = _aggregate_metrics(results)

    # Detect divergences
    divergences = _detect_divergences(aggregated, agg_config.divergence_threshold)

    # Per-rank metrics
    per_rank_metrics: dict[int, dict[str, float]] = {}
    if agg_config.include_per_rank:
        for item in results:
            if item.error is not None:
                continue
            metrics = item.state.get("metrics", {})
            if isinstance(metrics, dict):
                per_rank_metrics[item.rank] = {k: float(v) for k, v in metrics.items() if isinstance(v, (int, float))}

    # Histograms
    histograms: dict[str, list[dict[str, Any]]] = {}
    if agg_config.histogram_bins > 0:
        histograms = _compute_histograms(results, agg_config.histogram_bins)

    return DistributedRunResult(
        requested_world_size=world_size,
        completed_ranks=results,
        aggregated_metrics=aggregated,
        divergences=divergences,
        per_rank_metrics=per_rank_metrics,
        histograms=histograms,
    )
