"""CLI helper utilities: factory loading, snapshot building, JSON output."""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from ..dashboard import DashboardSnapshot
from ..memory import ExperimentMemory
from ..memory.artifacts import ArtifactRun
from ..memory.checkpoint import CheckpointManager
from ..memory.replay import ReplayEngine
from ..research import AutoResearchLoop

if TYPE_CHECKING:
    from ..memory.artifacts import ArtifactRegistry


def coerce_research_loop(value: Any, *, name: str) -> AutoResearchLoop:
    if isinstance(value, AutoResearchLoop):
        return value
    if isinstance(value, tuple) and len(value) in {3, 4}:
        question, proposals, runner = value[:3]
        proposal_generator = value[3] if len(value) == 4 else None
        return AutoResearchLoop(
            name=name,
            question=question,
            initial_proposals=list(proposals),
            runner=runner,
            proposal_generator=proposal_generator,
        )
    raise SystemExit(
        "Research factory must return AutoResearchLoop or (question, proposals, runner[, proposal_generator])."
    )


def load_workload_factory(spec: str) -> Any:
    module_name, separator, callable_name = spec.rpartition(":")
    if not separator or not module_name or not callable_name:
        raise SystemExit("Factory must be specified as module:function or /path/to/file.py:function")
    module_path = Path(module_name)
    if module_path.is_file():
        module_id = f"wetrain_workload_{abs(hash(str(module_path.resolve())))}"
        module_spec = importlib.util.spec_from_file_location(module_id, module_path)
        if module_spec is None or module_spec.loader is None:
            raise SystemExit(f"Could not load workload module: {module_path}")
        module = importlib.util.module_from_spec(module_spec)
        module_spec.loader.exec_module(module)
    else:
        if module_name.endswith(".py") or "/" in module_name or "\\" in module_name:
            raise SystemExit(f"Workload module file not found: {module_name}")
        try:
            module = importlib.import_module(module_name)
        except ModuleNotFoundError as exc:
            raise SystemExit(f"Workload module not found: {module_name}") from exc
    factory = getattr(module, callable_name, None)
    if factory is None or not callable(factory):
        raise SystemExit(f"Factory callable not found: {spec}")
    return factory


def runtime_result_summary(result: Any) -> dict[str, Any]:
    primary_metric = "loss"
    graph = result.graph.snapshot()
    metric_nodes = [name for name, node in graph.items() if node.get("kind") == "metric"]
    if metric_nodes:
        primary_metric = metric_nodes[0]
    return {
        "status": result.state.status,
        "step": result.state.step,
        "primary_metric": primary_metric,
        "final_metric": result.state.metric(primary_metric),
        "best_metric": result.state.best_metric,
        "artifact_manifest": graph.get("artifact_manifest", {}).get("config", {}).get("path"),
    }


def snapshot_from_run(run: ArtifactRun, *, metric: str = "loss", direction: str = "min") -> DashboardSnapshot:
    manifest = run.manifest
    latest = load_json_path(manifest.get("artifacts", {}).get("latest_checkpoint"))
    state = state_from_manifest(manifest)
    graph: dict[str, Any] = {}
    if latest is not None:
        state = latest.get("state", state) if isinstance(latest.get("state"), dict) else state
        graph = latest.get("graph", {}) if isinstance(latest.get("graph"), dict) else {}

    checkpoint_dir = existing_path(manifest.get("artifacts", {}).get("checkpoint_dir"))
    memory_path = existing_path(manifest.get("artifacts", {}).get("memory_path"))
    checkpoint_manager = CheckpointManager(checkpoint_dir) if checkpoint_dir is not None and checkpoint_dir.is_dir() else None
    memory = ExperimentMemory(memory_path) if memory_path is not None and memory_path.is_file() else None
    replay = ReplayEngine(checkpoint_manager=checkpoint_manager, memory=memory)
    frames = replay.frames(experiment=run.experiment)
    replay_payload = {
        "frame_count": len(frames),
        "steps": [frame.step for frame in frames],
        "metric_series": {metric: replay.metric_series(metric, experiment=run.experiment)},
        "summary": asdict(
            replay.metric_summary(metric, label=run.experiment, experiment=run.experiment, direction=direction)
        ),
    }
    memory_graph = memory.graph(experiment=run.experiment).to_dict() if memory is not None else None
    events = events_from_memory(memory, run.experiment) if memory is not None else []
    if not events:
        events = [
            {
                "kind": "manifest",
                "message": f"Run {run.experiment} finished with status={manifest.get('status', 'unknown')}",
                "step": manifest.get("step"),
                "payload": {"manifest_path": str(run.path)},
            }
        ]
    return DashboardSnapshot(
        experiment=run.experiment,
        state=state,
        graph=graph,
        events=events,
        replay=replay_payload,
        memory_graph=memory_graph,
    )


def state_from_manifest(manifest: dict[str, Any]) -> dict[str, Any]:
    return {
        "step": manifest.get("step", 0),
        "epoch": 0,
        "status": manifest.get("status", "unknown"),
        "metrics": dict(manifest.get("metrics", {})),
        "optimization": {},
        "representation": {},
        "runtime": {},
        "data": {},
        "learning_rate": manifest.get("learning_rate"),
        "best_metric": manifest.get("best_metric"),
        "goal_progress": None,
        "diagnostics": {},
        "history": {},
        "history_config": {},
    }


def events_from_memory(memory: ExperimentMemory, experiment: str) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for record in memory.timeline(experiment=experiment):
        metrics = record.get("metrics", {})
        metric_text = ", ".join(f"{name}={value}" for name, value in sorted(metrics.items()))
        message = metric_text or "memory snapshot"
        events.append(
            {
                "kind": "memory",
                "message": message,
                "step": record.get("step"),
                "payload": {"tags": record.get("tags", {})},
            }
        )
    return events


def memory_for_run(
    root: str | Path,
    experiment: str,
    *,
    storage: Any | None = None,
    storage_prefix: str = "",
) -> tuple[ArtifactRun, Any]:
    from ..memory.artifacts import ArtifactRegistry
    from ..memory.checkpoint import StorageAwareExperimentMemory, build_memory_storage

    registry = ArtifactRegistry(
        root,
        storage=storage,
        storage_prefix=storage_prefix,
        include_local=True,
    )
    run = registry.get(experiment)
    if run is None:
        raise SystemExit(f"Run not found: {experiment}")
    memory_path = existing_path(run.manifest.get("artifacts", {}).get("memory_path"))
    if memory_path is not None and memory_path.is_file():
        return run, ExperimentMemory(memory_path)
    if storage is not None:
        memory = build_memory_storage(
            Path(root) / experiment / "memory" / "records.jsonl",
            storage=storage,
            storage_prefix=f"{experiment}/memory",
        )
        if isinstance(memory, StorageAwareExperimentMemory) and memory.records():
            return run, memory
    raise SystemExit(f"Memory not found for run: {experiment}")


def storage_from_args(args: argparse.Namespace) -> Any | None:
    """Create an optional StorageBackend from CLI storage flags."""
    from ..memory.storage import StorageConfig

    storage_root = getattr(args, "storage_root", None)
    storage_backend = getattr(args, "storage_backend", None)
    storage_prefix = (getattr(args, "storage_prefix", None) or "").strip()
    if storage_root:
        return StorageConfig(
            backend_type="local",
            root=str(storage_root),
            prefix=storage_prefix,
        ).create_backend()
    if storage_backend:
        return StorageConfig(
            backend_type=str(storage_backend),
            root=str(getattr(args, "storage_local_root", None) or ".wetrain"),
            bucket=str(getattr(args, "storage_bucket", None) or ""),
            prefix=storage_prefix,
            endpoint_url=getattr(args, "storage_endpoint", None),
            region_name=getattr(args, "storage_region", None),
            profile_name=getattr(args, "storage_profile", None),
            project=getattr(args, "storage_project", None),
        ).create_backend()
    return None


def build_artifact_registry(args: argparse.Namespace) -> ArtifactRegistry:
    """Build an ArtifactRegistry from CLI args (local and/or storage scan)."""
    from ..memory.artifacts import ArtifactRegistry

    storage = storage_from_args(args)
    storage_prefix = (getattr(args, "storage_prefix", None) or "").strip()
    include_local = not bool(getattr(args, "storage_only", False))
    if storage is None and not include_local:
        raise SystemExit("--storage-only requires --storage-root or --storage-backend.")
    return ArtifactRegistry(
        getattr(args, "root", "artifacts"),
        storage=storage,
        storage_prefix=storage_prefix if storage is not None else "",
        include_local=include_local,
    )


def existing_path(value: Any) -> Path | None:
    if not isinstance(value, str) or not value:
        return None
    path = Path(value)
    return path if path.exists() else None


def load_json_path(value: Any) -> dict[str, Any] | None:
    path = existing_path(value)
    if path is None or not path.is_file():
        return None
    return cast(dict[str, Any] | None, json.loads(path.read_text(encoding="utf-8")))


def print_json(payload: Any) -> None:
    print(json.dumps(payload, indent=2, sort_keys=True))


def has_tracking_args(args: argparse.Namespace) -> bool:
    """Return True if any tracking argument was provided."""
    return (
        getattr(args, "wandb_project", None) is not None
        or getattr(args, "wandb_entity", None) is not None
        or getattr(args, "wandb_name", None) is not None
        or getattr(args, "wandb_offline", False)
        or getattr(args, "swanlab_project", None) is not None
        or getattr(args, "swanlab_name", None) is not None
        or getattr(args, "swanlab_mode", None) is not None
        or getattr(args, "tensorboard_dir", None) is not None
        or getattr(args, "track_metrics", None) is not None
        or getattr(args, "no_system_metrics", False)
    )


def apply_tracking(experiment: Any, args: argparse.Namespace) -> None:
    """Apply tracking configuration to an Experiment based on CLI args."""
    wandb_cfg: dict[str, Any] | bool = False
    if args.wandb_project or args.wandb_entity or args.wandb_name or args.wandb_offline:
        wandb_cfg = {"project": args.wandb_project or "wetrain"}
        if args.wandb_entity:
            wandb_cfg["entity"] = args.wandb_entity
        if args.wandb_name:
            wandb_cfg["name"] = args.wandb_name
        if args.wandb_offline:
            wandb_cfg["mode"] = "offline"

    swanlab_cfg: dict[str, Any] | bool = False
    if args.swanlab_project or args.swanlab_name or args.swanlab_mode:
        swanlab_cfg = {"project": args.swanlab_project or "wetrain"}
        if args.swanlab_name:
            swanlab_cfg["experiment_name"] = args.swanlab_name
        if args.swanlab_mode:
            swanlab_cfg["mode"] = args.swanlab_mode

    tb_cfg: dict[str, Any] | bool = False
    if args.tensorboard_dir:
        tb_cfg = {"log_dir": args.tensorboard_dir}

    if wandb_cfg or swanlab_cfg or tb_cfg:
        metrics = None
        if args.track_metrics:
            metrics = [m.strip() for m in args.track_metrics.split(",") if m.strip()]
        experiment.track(
            wandb=wandb_cfg,
            swanlab=swanlab_cfg,
            tensorboard=tb_cfg,
            metrics=metrics,
            interval=args.track_interval,
            log_system_metrics=not args.no_system_metrics,
        )


def tracking_info(args: argparse.Namespace) -> dict[str, Any]:
    """Build a tracking configuration summary dict from CLI args."""
    info: dict[str, Any] = {}
    if args.wandb_project or args.wandb_entity or args.wandb_name or args.wandb_offline:
        info["wandb"] = {"project": args.wandb_project or "wetrain"}
        if args.wandb_entity:
            info["wandb"]["entity"] = args.wandb_entity
        if args.wandb_name:
            info["wandb"]["name"] = args.wandb_name
        if args.wandb_offline:
            info["wandb"]["mode"] = "offline"
    if args.swanlab_project or args.swanlab_name or args.swanlab_mode:
        info["swanlab"] = {"project": args.swanlab_project or "wetrain"}
        if args.swanlab_name:
            info["swanlab"]["name"] = args.swanlab_name
        if args.swanlab_mode:
            info["swanlab"]["mode"] = args.swanlab_mode
    if args.tensorboard_dir:
        info["tensorboard"] = {"log_dir": args.tensorboard_dir}
    info["interval"] = args.track_interval
    if args.track_metrics:
        info["metrics"] = [m.strip() for m in args.track_metrics.split(",") if m.strip()]
    info["system_metrics"] = not args.no_system_metrics
    return info


def apply_experiment_overrides(experiment: Any, overrides: dict[str, Any]) -> None:
    """Apply override dict to an Experiment."""
    for key, value in overrides.items():
        if key == "max_steps":
            experiment.goal_config.max_steps = int(value)
        elif key == "name":
            experiment.name = str(value)
        elif key == "primary_metric":
            experiment.goal_config.primary_metric = str(value)
        elif key == "direction":
            experiment.goal_config.direction = str(value)
        elif key == "target":
            experiment.goal_config.target = float(value) if value is not None else None
        elif key == "steps_per_epoch":
            experiment.goal_config.steps_per_epoch = int(value)
        elif hasattr(experiment, key):
            setattr(experiment, key, value)
