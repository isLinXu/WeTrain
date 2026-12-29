"""CLI sub-command handlers for all wetrain commands."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from ..dashboard import DashboardExporter, MemoryGraphDashboardExporter, MultiRunDashboardExporter, serve_dashboard
from ..harness import BottleneckAnalyzer, HarnessReporter, StepProfiler
from ..memory.artifacts import ArtifactRegistry
from ..memory.export import MemoryGraphExporter
from ..memory.store import SQLiteMemoryStore
from ..ops.readiness import ProductionReadinessChecker
from ..ops.search import SearchSpace, run_spec_search
from ..ops.specs import TorchExecutionSpec
from ..stability import (
    SoakTestConfig,
    ValidationSuiteConfig,
    run_bridge_validation_suite,
    run_synthetic_bridge_soak,
    run_workload_bridge_soak,
)
from .helpers import (
    apply_experiment_overrides,
    apply_tracking,
    build_artifact_registry,
    coerce_research_loop,
    has_tracking_args,
    load_workload_factory,
    memory_for_run,
    print_json,
    runtime_result_summary,
    snapshot_from_run,
    storage_from_args,
    tracking_info,
)


def _with_tracking_patched(args: argparse.Namespace, fn: Any) -> Any:
    """Temporarily patch experiment_from_spec to inject tracking config."""
    if not has_tracking_args(args):
        return fn()

    from ..ops import spec_runner as sr

    original = sr.experiment_from_spec

    def _patched(*a: Any, **kw: Any) -> Any:
        exp = original(*a, **kw)
        apply_tracking(exp, args)
        return exp

    sr.experiment_from_spec = _patched
    try:
        return fn()
    finally:
        sr.experiment_from_spec = original


def handle_artifact_list(args: argparse.Namespace) -> int:
    registry = build_artifact_registry(args)
    summaries = registry.summaries()
    if args.json:
        print_json(summaries)
        return 0
    if not summaries:
        print("No runs found.")
        return 0
    print("experiment\tstatus\tstep\tbest_metric\tartifact_root\tstorage_key")
    for item in summaries:
        print(
            "\t".join(
                [
                    str(item.get("experiment", "")),
                    str(item.get("status", "")),
                    str(item.get("step", "")),
                    str(item.get("best_metric", "")),
                    str(item.get("artifact_root", "")),
                    str(item.get("storage_key", "") or ""),
                ]
            )
        )
    return 0


def handle_artifact_index(args: argparse.Namespace) -> int:
    registry = build_artifact_registry(args)
    output = registry.export_index(
        args.output,
        metric=args.metric,
        direction=args.direction,
        mirror_storage=bool(getattr(args, "mirror_storage", False)),
    )
    print(str(output))
    return 0


def handle_dashboard_export(args: argparse.Namespace) -> int:
    registry = ArtifactRegistry(args.root)
    run = registry.get(args.run)
    if run is None:
        raise SystemExit(f"Run not found: {args.run}")
    snapshot = snapshot_from_run(run, metric=args.metric, direction=args.direction)
    output_dir = Path(args.output) if args.output is not None else run.root / "dashboard"
    export = DashboardExporter(output_dir).export(snapshot)
    payload = {"json_path": str(export.json_path), "html_path": str(export.html_path), "experiment": run.experiment}
    if args.json:
        print_json(payload)
    else:
        print(str(export.html_path))
    return 0


def handle_dashboard_compare(args: argparse.Namespace) -> int:
    registry = ArtifactRegistry(args.root)
    selected = None
    if args.runs:
        selected = {item.strip() for item in args.runs.split(",") if item.strip()}
    runs = [run for run in registry.runs() if selected is None or run.experiment in selected]
    missing = sorted(selected - {run.experiment for run in runs}) if selected is not None else []
    if missing:
        raise SystemExit(f"Run not found: {', '.join(missing)}")
    snapshots = [snapshot_from_run(run, metric=args.metric, direction=args.direction) for run in runs]
    output_dir = Path(args.output) if args.output is not None else Path(args.root) / "dashboard"
    export = MultiRunDashboardExporter(output_dir).export(snapshots)
    payload = {"json_path": str(export.json_path), "html_path": str(export.html_path), "run_count": len(snapshots)}
    if args.json:
        print_json(payload)
    else:
        print(str(export.html_path))
    return 0


def handle_dashboard_serve(args: argparse.Namespace) -> int:
    """Start a live-reload file server for a dashboard directory."""

    directory = Path(args.directory) if args.directory else Path(args.root) / "dashboard"
    if not directory.exists():
        # Try to auto-export the latest run if directory does not exist.
        registry = ArtifactRegistry(args.root)
        runs = list(registry.runs())
        if not runs:
            raise SystemExit(f"No dashboard directory and no runs found under: {args.root}")
        run = runs[0]
        snapshot = snapshot_from_run(run, metric="loss", direction="min")
        export = DashboardExporter(directory).export(snapshot)
        directory = export.html_path.parent
    serve_dashboard(str(directory), port=args.port, open_browser=not args.no_browser)
    return 0


def handle_memory_graph(args: argparse.Namespace) -> int:
    storage = storage_from_args(args)
    run, memory = memory_for_run(
        args.root,
        args.run,
        storage=storage,
        storage_prefix=(getattr(args, "storage_prefix", None) or ""),
    )
    output_path = Path(args.output) if args.output is not None else run.root / "memory" / "graph.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    graph_path = memory.save_graph(output_path, experiment=run.experiment)
    graph = memory.graph(experiment=run.experiment)
    payload = {
        "experiment": run.experiment,
        "graph_path": str(graph_path),
        "node_count": len(graph.nodes),
        "edge_count": len(graph.edges),
    }
    if args.json:
        print_json(payload)
    else:
        print(str(graph_path))
    return 0


def handle_memory_export(args: argparse.Namespace) -> int:
    storage = storage_from_args(args)
    run, memory = memory_for_run(
        args.root,
        args.run,
        storage=storage,
        storage_prefix=(getattr(args, "storage_prefix", None) or ""),
    )
    graph = memory.graph(experiment=run.experiment)
    output_dir = Path(args.output) if args.output is not None else run.root / "external"
    export = MemoryGraphExporter(output_dir).export(graph)
    payload = {
        "experiment": run.experiment,
        "cypher_path": str(export.cypher_path),
        "vector_documents_path": str(export.vector_documents_path),
        "node_count": len(graph.nodes),
        "edge_count": len(graph.edges),
    }
    if args.json:
        print_json(payload)
    else:
        print(str(export.vector_documents_path))
    return 0


def handle_memory_dashboard(args: argparse.Namespace) -> int:
    storage = storage_from_args(args)
    run, memory = memory_for_run(
        args.root,
        args.run,
        storage=storage,
        storage_prefix=(getattr(args, "storage_prefix", None) or ""),
    )
    graph = memory.graph(experiment=run.experiment)
    output_dir = Path(args.output) if args.output is not None else run.root / "memory-dashboard"
    export = MemoryGraphDashboardExporter(output_dir).export(run.experiment, graph)
    payload = {
        "experiment": run.experiment,
        "json_path": str(export.json_path),
        "html_path": str(export.html_path),
        "node_count": len(graph.nodes),
        "edge_count": len(graph.edges),
    }
    if args.json:
        print_json(payload)
    else:
        print(str(export.html_path))
    return 0


def handle_memory_index(args: argparse.Namespace) -> int:
    from ..memory.store import memory_store_storage_key

    storage = storage_from_args(args)
    run, memory = memory_for_run(
        args.root,
        args.run,
        storage=storage,
        storage_prefix=(getattr(args, "storage_prefix", None) or ""),
    )
    graph = memory.graph(experiment=run.experiment)
    output_path = Path(args.output) if args.output is not None else run.root / "memory-store.sqlite"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    store = SQLiteMemoryStore(output_path)
    stats = store.upsert_graph(graph)
    storage_uri = None
    storage_key = None
    if storage is not None and bool(getattr(args, "mirror_storage", False)):
        storage_key = memory_store_storage_key(run.experiment)
        storage_uri = store.push_to_storage(storage, storage_key)
    payload = {
        "experiment": run.experiment,
        "store_path": str(output_path),
        "node_count": stats.node_count,
        "edge_count": stats.edge_count,
        "document_count": stats.document_count,
        "storage_key": storage_key,
        "storage_uri": storage_uri,
    }
    if args.json:
        print_json(payload)
    else:
        print(str(output_path))
    return 0


def handle_memory_search(args: argparse.Namespace) -> int:
    from ..memory.store import memory_store_storage_key

    store_path = Path(args.store)
    storage = storage_from_args(args)
    if (not store_path.exists()) and storage is not None:
        run_name = getattr(args, "run", None)
        if not run_name:
            raise SystemExit("Pulling a missing --store from storage requires --run.")
        key = memory_store_storage_key(str(run_name))
        store = SQLiteMemoryStore.pull_from_storage(storage, key, store_path)
    else:
        store = SQLiteMemoryStore(store_path)
    documents = [document.to_dict() for document in store.search_documents(args.query, limit=args.limit)]
    if args.json:
        print_json(documents)
    else:
        for document in documents:
            print(f"{document['id']}\t{document['text']}")
    return 0


def handle_spec_run(args: argparse.Namespace) -> int:
    from ..ops.spec_runner import run_spec

    spec = TorchExecutionSpec.from_json(args.path)
    result = _with_tracking_patched(args, lambda: run_spec(spec))
    payload = runtime_result_summary(result)
    if has_tracking_args(args):
        payload["tracking"] = tracking_info(args)
    if args.json:
        print_json(payload)
    else:
        print(f"status={payload['status']}")
        print(f"step={payload['step']}")
        print(f"{payload['primary_metric']}={payload['final_metric']}")
        if has_tracking_args(args):
            print(f"tracking=enabled ({','.join(payload['tracking'].keys())})")
    return 0


def handle_spec_search(args: argparse.Namespace) -> int:
    spec = TorchExecutionSpec.from_json(args.path)
    lrs = [float(item.strip()) for item in args.lrs.split(",") if item.strip()]
    search = run_spec_search(
        spec,
        SearchSpace(optimizer_lrs=lrs),
        metric=args.metric,
        direction=args.direction,
    )
    payload = search.to_dict()
    if args.json:
        print_json(payload)
    else:
        best = payload.get("best") or {}
        print(f"runs={len(payload.get('runs', []))}")
        print(f"best={best.get('label')}")
        print(f"{args.metric}={best.get('metric')}")
    return 0


def handle_research_ablate(args: argparse.Namespace) -> int:
    import sys
    from contextlib import redirect_stdout

    from ..research import AblationStudy, ResearchRunResult, render_ablation_markdown

    study = AblationStudy.from_dict(json.loads(Path(args.request).read_text(encoding="utf-8")))
    if args.results:
        payload = json.loads(Path(args.results).read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            if payload.get("plan") != study.plan():
                raise SystemExit("Archived design differs from the requested ablation.")
            payload = payload["runs"]
        result = study.analyze([ResearchRunResult(**r) for r in payload])
    elif args.runner:
        with redirect_stdout(sys.stderr):
            result = study.run(load_workload_factory(args.runner))
    else:
        if args.markdown:
            raise SystemExit("Markdown reporting requires --results or --runner.")
        print_json(study.plan())
        return 0
    if args.markdown:
        print(render_ablation_markdown(result), end="")
    else:
        print_json(result)
    return 2 if result["induction"]["incomplete"] else 0


def handle_research_run(args: argparse.Namespace) -> int:
    factory_result = load_workload_factory(args.factory)()
    loop = coerce_research_loop(factory_result, name=args.name)
    loop.name = args.name
    if args.rounds is not None:
        loop.max_rounds = args.rounds
    loop.output_dir = Path(args.root) / args.name
    report = _with_tracking_patched(args, loop.run)
    payload = report.to_dict()
    if has_tracking_args(args):
        payload["tracking"] = tracking_info(args)
    if args.json:
        print_json(payload)
    else:
        best = payload.get("best_run") or {}
        print(f"name={payload['name']}")
        print(f"passed={str(payload['passed']).lower()}")
        print(f"rounds={payload['rounds_completed']}")
        print(f"best={best.get('proposal_id')}")
        print(f"{payload['question']['primary_metric']}={best.get('metric')}")
        print(f"report={payload['report_path']}")
        print(f"graph={payload['graph_path']}")
        if has_tracking_args(args):
            print("tracking=enabled")
    return 0 if report.passed else 2


def handle_readiness_artifact(args: argparse.Namespace) -> int:
    run = ArtifactRegistry(args.root).get(args.run)
    if run is None:
        raise SystemExit(f"Run not found: {args.run}")
    report = ProductionReadinessChecker().check_manifest(run.manifest, target=run.experiment)
    payload = report.to_dict()
    if args.json:
        print_json(payload)
    else:
        print(f"target={payload['target']}")
        print(f"ready={str(payload['ready']).lower()}")
        print(f"score={payload['score']}")
        for issue in payload["issues"]:
            print(
                "\t".join(
                    [
                        issue["severity"],
                        issue["code"],
                        issue["message"],
                        issue["recommendation"],
                    ]
                )
            )
    return 0 if report.ready else 2


def handle_readiness_soak(args: argparse.Namespace) -> int:
    report = run_synthetic_bridge_soak(
        SoakTestConfig(
            name=args.name,
            steps=args.steps,
            artifact_dir=Path(args.root),
            event_max_events=args.event_max_events,
            history_max_points=args.history_max_points,
        )
    )
    payload = report.to_dict()
    if args.json:
        print_json(payload)
    else:
        print(f"name={payload['name']}")
        print(f"passed={str(payload['passed']).lower()}")
        print(f"steps={payload['steps_completed']}/{payload['steps_requested']}")
        print(f"status={payload['status']}")
        print(f"readiness_score={payload['readiness']['score']}")
        for check in payload["checks"]:
            state = "PASS" if check["passed"] else "FAIL"
            print(f"{state}\t{check['code']}\t{check['message']}")
    return 0 if report.passed else 2


def handle_readiness_workload(args: argparse.Namespace) -> int:
    experiment, step_fn = load_workload_factory(args.factory)()
    if has_tracking_args(args):
        apply_tracking(experiment, args)
    name = args.name or experiment.name
    steps = args.steps if args.steps is not None else experiment.goal_config.max_steps
    report = run_workload_bridge_soak(
        experiment,
        step_fn,
        SoakTestConfig(
            name=name,
            steps=steps,
            artifact_dir=Path(args.root),
            event_max_events=args.event_max_events,
            history_max_points=args.history_max_points,
        ),
    )
    payload = report.to_dict()
    if has_tracking_args(args):
        payload["tracking"] = tracking_info(args)
    if args.json:
        print_json(payload)
    else:
        print(f"name={payload['name']}")
        print(f"passed={str(payload['passed']).lower()}")
        print(f"steps={payload['steps_completed']}/{payload['steps_requested']}")
        print(f"status={payload['status']}")
        print(f"readiness_score={payload['readiness']['score']}")
        for check in payload["checks"]:
            state = "PASS" if check["passed"] else "FAIL"
            print(f"{state}\t{check['code']}\t{check['message']}")
        if has_tracking_args(args):
            print("tracking=enabled")
    return 0 if report.passed else 2


def handle_readiness_batch(args: argparse.Namespace) -> int:
    report = run_bridge_validation_suite(
        ValidationSuiteConfig(
            name=args.name,
            artifact_dir=Path(args.root),
            smoke_steps=args.smoke_steps,
            retention_steps=args.retention_steps,
            effectiveness_steps=args.effectiveness_steps,
            event_max_events=args.event_max_events,
            history_max_points=args.history_max_points,
            retention_event_max_events=args.retention_event_max_events,
            retention_history_max_points=args.retention_history_max_points,
            min_relative_improvement=args.min_relative_improvement,
        )
    )
    payload = report.to_dict()
    if args.json:
        print_json(payload)
    else:
        print(f"name={payload['name']}")
        print(f"passed={str(payload['passed']).lower()}")
        summary = payload["summary"]
        print(f"soaks={summary['soak_passed']}/{summary['soak_total']}")
        print(f"effectiveness={str(summary['effectiveness_passed']).lower()}")
        print(f"relative_improvement={payload['effectiveness']['relative_improvement']}")
        for check in payload["checks"]:
            state = "PASS" if check["passed"] else "FAIL"
            print(f"{state}\t{check['code']}\t{check['message']}")
    return 0 if report.passed else 2


def handle_track_run(args: argparse.Namespace) -> int:
    experiment, step_fn = load_workload_factory(args.factory)()
    if has_tracking_args(args):
        apply_tracking(experiment, args)
    name = args.name or experiment.name
    steps = args.steps if args.steps is not None else experiment.goal_config.max_steps
    experiment.name = name
    experiment.goal_config.max_steps = steps
    experiment.artifacts(Path(args.root))
    experiment.runtime(step_fn)
    result = experiment.run()
    payload = runtime_result_summary(result)
    if has_tracking_args(args):
        payload["tracking"] = tracking_info(args)
    if args.json:
        print_json(payload)
    else:
        print(f"status={payload['status']}")
        print(f"step={payload['step']}")
        print(f"{payload['primary_metric']}={payload['final_metric']}")
        if has_tracking_args(args):
            print("tracking=enabled")
    return 0


def handle_serve(args: argparse.Namespace) -> int:
    """Start the WeTrain FastAPI server using uvicorn."""
    from importlib.util import find_spec

    missing = [name for name in ("uvicorn", "fastapi") if find_spec(name) is None]
    if missing:
        raise SystemExit(
            f"wetrain serve requires {', '.join(missing)}. "
            'Install the server dependencies with python -m pip install "wetrain[server]".'
        )
    import uvicorn

    uvicorn.run(
        "wetrain.server.app:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        workers=args.workers if not args.reload else 1,
    )
    return 0


def _extract_harness_records(result: Any) -> StepProfiler:
    """Build a StepProfiler from a RuntimeResult using history data."""
    profiler = StepProfiler()

    # Try to get step_latency_ms series from history (recorded by torch adapter)
    total_series = (
        result.state.history.get("metrics.step_latency_ms")
        or result.state.history.get("step_latency_ms")
    )
    data = result.state.data
    latest_work_units = data.get("work_units")
    latest_work_unit_name = data.get("work_unit_name")
    if not total_series:
        # Fallback: single-step from current diagnostics
        latency_breakdown = result.state.diagnostics.get("latency_breakdown")
        if latency_breakdown is not None or "step_latency_ms" in result.state.diagnostics:
            diagnostics = dict(result.state.diagnostics)
            if "work_units" in data:
                diagnostics.setdefault("work_units", latest_work_units)
            if "work_unit_name" in data:
                diagnostics.setdefault("work_unit_name", latest_work_unit_name)
            if "work_unit_scope" in data:
                diagnostics.setdefault("work_unit_scope", data["work_unit_scope"])
            profiler.record(result.state.step, diagnostics)
        return profiler

    # History keys for breakdown components (stored in metrics layer by torch adapter)
    stage_keys = {
        "data_loading_ms": result.state.history.get("metrics.data_loading_ms") or result.state.history.get("data_loading_ms"),
        "forward_ms": result.state.history.get("metrics.forward_ms") or result.state.history.get("forward_ms"),
        "backward_ms": result.state.history.get("metrics.backward_ms") or result.state.history.get("backward_ms"),
        "optimizer_ms": result.state.history.get("metrics.optimizer_ms") or result.state.history.get("optimizer_ms"),
        "metric_collection_ms": result.state.history.get("metrics.metric_collection_ms") or result.state.history.get("metric_collection_ms"),
    }
    # Convert list of (step, value) to dict for O(1) lookup
    stage_by_step: dict[str, dict[int, Any]] = {}
    for stage, series in stage_keys.items():
        if series:
            stage_by_step[stage] = {int(step): value for step, value in series}

    work_units_series = result.state.history.get("data.work_units") or result.state.history.get("work_units")
    work_names_series = result.state.categorical_history.get("data.work_unit_name")
    work_scopes_series = result.state.categorical_history.get("data.work_unit_scope")
    work_units_by_step = {int(step): value for step, value in work_units_series or []}
    work_names_by_step = {int(step): value for step, value in work_names_series or []}
    work_scopes_by_step = {int(step): value for step, value in work_scopes_series or []}

    for step, total_ms in total_series:
        step = int(step)
        breakdown: dict[str, Any] = {"total_ms": total_ms}
        for stage in stage_keys:
            breakdown[stage] = stage_by_step.get(stage, {}).get(step, 0.0)
        if step in work_units_by_step:
            breakdown["work_units"] = work_units_by_step[step]
            if work_names_series:
                if step in work_names_by_step:
                    breakdown["work_unit_name"] = work_names_by_step[step]
            elif latest_work_unit_name is not None:
                # Older snapshots may contain numeric work history without the
                # categorical per-step unit history added by newer runtimes.
                breakdown["work_unit_name"] = latest_work_unit_name
            if work_scopes_series:
                if step in work_scopes_by_step:
                    breakdown["work_unit_scope"] = work_scopes_by_step[step]
            elif data.get("work_unit_scope") is not None:
                breakdown["work_unit_scope"] = data["work_unit_scope"]
        elif step in work_names_by_step:
            # A unit label without the matching numeric count is a partial
            # declaration and must be rejected by StepProfiler.
            breakdown["work_unit_name"] = work_names_by_step[step]
        elif latest_work_unit_name is not None:
            # An explicit unit without a matching per-step count is incomplete
            # evidence and must not silently fall back to per-step ranking.
            breakdown["work_unit_name"] = latest_work_unit_name
            if step == result.state.step and latest_work_units is not None:
                breakdown["work_units"] = latest_work_units
        profiler.record(step, {"latency_breakdown": breakdown})

    return profiler


def handle_harness_profile(args: argparse.Namespace) -> int:
    warmup_steps = _harness_warmup_steps(args)
    experiment, step_fn = load_workload_factory(args.factory)()
    if has_tracking_args(args):
        apply_tracking(experiment, args)
    if args.steps is not None:
        experiment.goal_config.max_steps = args.steps
    if args.name is not None:
        experiment.name = args.name
    experiment.artifacts(Path(args.root))
    experiment.runtime(step_fn)
    result = experiment.run()

    profiler = _extract_harness_records(result)
    profiler.discard_warmup(warmup_steps)
    analyzer = BottleneckAnalyzer()
    reporter = HarnessReporter(
        profiler,
        analyzer,
        run_status=result.state.status,
        training_steps=result.state.step,
        warmup_steps=warmup_steps,
    )

    if args.output:
        Path(args.output).write_text(reporter.to_json(), encoding="utf-8")

    if args.json:
        print_json(reporter.to_dict())
    else:
        print(reporter.to_markdown())

    if has_tracking_args(args):
        from ..ops.tracking import SwanLabTracker, TensorBoardTracker, TrackerHub, WandBTracker

        hub = TrackerHub()
        if args.wandb_project or args.wandb_entity or args.wandb_name or getattr(args, "wandb_offline", False):
            wandb_cfg: dict[str, Any] = {"project": args.wandb_project or "wetrain"}
            if args.wandb_entity:
                wandb_cfg["entity"] = args.wandb_entity
            if args.wandb_name:
                wandb_cfg["name"] = args.wandb_name
            if getattr(args, "wandb_offline", False):
                wandb_cfg["mode"] = "offline"
            hub.add(WandBTracker(**wandb_cfg))
        if args.swanlab_project or args.swanlab_name or args.swanlab_mode:
            swanlab_cfg: dict[str, Any] = {"project": args.swanlab_project or "wetrain"}
            if args.swanlab_name:
                swanlab_cfg["experiment_name"] = args.swanlab_name
            if args.swanlab_mode:
                swanlab_cfg["mode"] = args.swanlab_mode
            hub.add(SwanLabTracker(**swanlab_cfg))
        if args.tensorboard_dir:
            hub.add(TensorBoardTracker(log_dir=args.tensorboard_dir))
        reporter.emit_to_tracker(hub)
        hub.finish()

    return 0 if HarnessReporter.comparison_summary([reporter.to_dict()])["winner"] is not None else 2


def handle_harness_benchmark(args: argparse.Namespace) -> int:
    warmup_steps = _harness_warmup_steps(args)
    config_path = Path(args.config)
    if not config_path.exists():
        raise SystemExit(f"Config file not found: {args.config}")
    configs = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(configs, list):
        raise SystemExit("Config file must contain a JSON list of experiment override dicts.")

    results: list[dict[str, Any]] = []
    for i, overrides in enumerate(configs):
        if not isinstance(overrides, dict):
            raise SystemExit(f"Config entry {i} is not a dict.")
        run_status = "failed"
        phase = "execution"
        try:
            experiment, step_fn = load_workload_factory(args.factory)()
            if has_tracking_args(args):
                apply_tracking(experiment, args)
            apply_experiment_overrides(experiment, overrides)
            experiment.artifacts(Path(args.root))
            experiment.runtime(step_fn)
            result = experiment.run()
            run_status = result.state.status
            phase = "profiling"

            profiler = _extract_harness_records(result)
            profiler.discard_warmup(warmup_steps)
            analyzer = BottleneckAnalyzer()
            reporter = HarnessReporter(
                profiler,
                analyzer,
                run_status=result.state.status,
                training_steps=result.state.step,
                warmup_steps=warmup_steps,
            )
            report = reporter.to_dict()
            if run_status in {"failed", "error"}:
                report["execution_error"] = result.state.diagnostics.get("exception")
        except Exception as exc:  # noqa: BLE001
            report = {"status": run_status, "summary": {}, "bottlenecks": [],
                      "recommendations": [], f"{phase}_error": repr(exc)}
        report["config"] = dict(overrides)
        results.append({"config": overrides, "report": report})

    if args.output:
        Path(args.output).write_text(json.dumps(results, indent=2, sort_keys=True), encoding="utf-8")

    comparison = HarnessReporter.comparison_summary([r["report"] for r in results])
    if args.json:
        print_json(comparison)
    else:
        _print_benchmark_table(results)

    return 0 if comparison["winner"] is not None else 2


def _harness_warmup_steps(args: argparse.Namespace) -> int:
    warmup_steps = getattr(args, "warmup_steps", 0)
    if type(warmup_steps) is not int or warmup_steps < 0:
        raise SystemExit("--warmup-steps must be a non-negative integer")
    return warmup_steps


def _print_benchmark_table(results: list[dict[str, Any]]) -> None:
    comparison = HarnessReporter.comparison_summary([r["report"] for r in results])
    winner = comparison["winner"]

    print("## Benchmark Comparison")
    print("")
    print(
        "| Config | Train Steps | Warmup | Timed Samples | Work Units | "
        "Ranked Mean (ms) | Mean Unit | P95 step (ms) | Bottlenecks | Winner? |"
    )
    print("|--------|-------------|--------|---------------|------------|-----------------|-----------|---------------|-------------|---------|")
    for i, r in enumerate(results):
        config = comparison["configs"][i]
        mean = config["comparison_mean_ms"]
        mean_unit = config["comparison_unit"]
        p95 = config["p95_total_ms"]
        mean_text = f"{mean:.3f}" if mean is not None else "N/A"
        p95_text = f"{p95:.3f}" if p95 is not None else "N/A"
        work_units = config["total_work_units"]
        work_units_text = f"{work_units:g} {config['work_unit_name']}" if work_units is not None else "N/A"
        winner_mark = "✓" if i == winner else ""
        config_str = json.dumps(r["config"])
        if i == winner:
            config_str = f"**{config_str}**"
        print(
            f"| {config_str} | {config['training_steps']} | {config['warmup_steps']} | "
            f"{config['steps']} | {work_units_text} | {mean_text} | {mean_unit} | {p95_text} | "
            f"{config['bottleneck_count']} | {winner_mark} |"
        )
    excluded = [(i, config) for i, config in enumerate(comparison["configs"]) if not config["eligible"]]
    if excluded:
        print("\nExcluded configurations:")
        for i, config in excluded:
            print(f"- Config {i}: status={config['status']!r}; {config['exclusion_reason']}.")

    recommendations = comparison.get("recommendations", [])
    if recommendations:
        print("")
        print("## Actionable Recommendations")
        print("")
        for i, rec in enumerate(recommendations, 1):
            print(f"{i}. {rec}")
