"""CLI argument parser construction."""

from __future__ import annotations

import argparse
from typing import Any

from .. import __version__
from .control_demos import handle_demo
from .handlers import (
    handle_artifact_index,
    handle_artifact_list,
    handle_dashboard_compare,
    handle_dashboard_export,
    handle_dashboard_serve,
    handle_harness_benchmark,
    handle_harness_profile,
    handle_memory_dashboard,
    handle_memory_export,
    handle_memory_graph,
    handle_memory_index,
    handle_memory_search,
    handle_readiness_artifact,
    handle_readiness_batch,
    handle_readiness_soak,
    handle_readiness_workload,
    handle_research_ablate,
    handle_research_run,
    handle_serve,
    handle_spec_run,
    handle_spec_search,
    handle_track_run,
)
from .safety_demo import handle_safety


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="wetrain",
        description="Test training policies and inspect runs with WeTrain.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Try a CPU demo without a model download:\n"
            "  wetrain demo safety          Compare three ways to handle a bad update.\n"
            "  wetrain demo safety --clean  Repeat with clean data.\n"
            "  wetrain demo --help          Explore all six demos.\n"
            "Replay your own CSV (step, grad_norm, optional committed):\n"
            "  wetrain-control replay run.csv --max-grad-norm 6 --html-out report.html"
        ),
    )
    parser.add_argument("--version", action="version", version=f"wetrain {__version__}")
    subcommands = parser.add_subparsers(dest="command", required=True)

    demo = subcommands.add_parser(
        "demo",
        help="Run offline demonstrations.",
        description="Run a CPU demo with synthetic inputs and no extra dependencies.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  wetrain demo safety\n"
            "  wetrain demo safety --clean\n"
            "  wetrain demo replay --max-kl 0.2 --json"
        ),
    )
    demos = demo.add_subparsers(dest="demo_name", required=True)
    for name, description in (
        ("safety", "Compare AdamW fault handling on CPU."),
        ("distributed", "Compare independent and shared vetoes across two simulated ranks."),
        ("recovery", "Recover from a damaged checkpoint with verified anchors."),
        ("adaptive-lr", "Compare fixed and adaptive rates on a scalar SGD task."),
        ("agent", "Check scripted learning-rate proposals with the local MCP tool."),
        ("replay", "Compare KL thresholds on the same synthetic flight log."),
    ):
        command = demos.add_parser(name, help=description, description=description)
        command.add_argument("--clean", action="store_true", help="Run the fault-free control.")
        command.add_argument("--json", action="store_true", help="Print machine-readable results.")
        if name == "safety":
            command.add_argument("--max-grad-norm", type=float, default=6.0, help="Veto threshold (default: 6).")
        if name == "replay":
            command.add_argument("--max-kl", type=float, default=0.1, help="Candidate KL limit (default: 0.1).")
        command.set_defaults(handler=handle_safety if name == "safety" else handle_demo)

    _add_artifact_subcommands(subcommands)
    _add_dashboard_subcommands(subcommands)
    _add_memory_subcommands(subcommands)
    _add_spec_subcommands(subcommands)
    _add_research_subcommands(subcommands)
    _add_readiness_subcommands(subcommands)
    _add_track_subcommands(subcommands)
    _add_harness_subcommands(subcommands)
    _add_serve_subcommand(subcommands)

    return parser


def _add_harness_subcommands(subcommands: argparse._SubParsersAction[Any]) -> None:
    harness = subcommands.add_parser("harness", help="Runtime performance profiling and benchmarking.")
    harness_commands = harness.add_subparsers(dest="harness_command", required=True)

    harness_profile = harness_commands.add_parser("profile", help="Profile a workload and analyze bottlenecks.")
    harness_profile.add_argument(
        "--factory",
        required=True,
        help="Factory callable as module:function or /path/to/file.py:function. It must return (experiment, step_fn).",
    )
    harness_profile.add_argument("--root", default="artifacts", help="Artifact root for the run.")
    harness_profile.add_argument("--name", default=None, help="Experiment/run name.")
    harness_profile.add_argument("--steps", type=int, default=None, help="Number of steps to run.")
    harness_profile.add_argument("--warmup-steps", type=int, default=0, help="Exclude timing samples through this native step.")
    harness_profile.add_argument("--output", default=None, help="Output path for JSON report.")
    harness_profile.add_argument("--json", action="store_true", help="Emit JSON instead of markdown.")
    _add_tracking_args(harness_profile)
    harness_profile.set_defaults(handler=handle_harness_profile)

    harness_benchmark = harness_commands.add_parser("benchmark", help="Benchmark a workload across configs.")
    harness_benchmark.add_argument(
        "--factory",
        required=True,
        help="Factory callable as module:function or /path/to/file.py:function. It must return (experiment, step_fn).",
    )
    harness_benchmark.add_argument(
        "--config",
        required=True,
        help="Path to a JSON config file (list of experiment override dicts).",
    )
    harness_benchmark.add_argument("--root", default="artifacts", help="Artifact root for runs.")
    harness_benchmark.add_argument("--warmup-steps", type=int, default=0, help="Exclude the same initial native steps in every config.")
    harness_benchmark.add_argument("--output", default=None, help="Output path for JSON report.")
    harness_benchmark.add_argument("--json", action="store_true", help="Emit JSON instead of a table.")
    _add_tracking_args(harness_benchmark)
    harness_benchmark.set_defaults(handler=handle_harness_benchmark)


def _add_tracking_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--wandb-project", default=None, help="WandB project name.")
    parser.add_argument("--wandb-entity", default=None, help="WandB entity/team name.")
    parser.add_argument("--wandb-name", default=None, help="WandB run name.")
    parser.add_argument("--wandb-offline", action="store_true", help="Run WandB in offline mode.")
    parser.add_argument("--swanlab-project", default=None, help="SwanLab project name.")
    parser.add_argument("--swanlab-name", default=None, help="SwanLab experiment name.")
    parser.add_argument("--swanlab-mode", choices=["cloud", "local", "disabled"], default=None, help="SwanLab mode.")
    parser.add_argument("--tensorboard-dir", default=None, help="TensorBoard log directory.")
    parser.add_argument("--track-interval", type=int, default=1, help="Tracking log interval (steps).")
    parser.add_argument("--track-metrics", default=None, help="Comma-separated metric names to track.")
    parser.add_argument("--no-system-metrics", action="store_true", help="Disable automatic system metrics logging.")


def _add_storage_scan_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--storage-root",
        default=None,
        help="Local storage backend root to scan (in addition to --root unless --storage-only).",
    )
    parser.add_argument(
        "--storage-backend",
        choices=["local", "memory", "s3", "gcs"],
        default=None,
        help="Optional storage backend type. Prefer --storage-root for local mirrors.",
    )
    parser.add_argument("--storage-bucket", default=None, help="Bucket for s3/gcs backends.")
    parser.add_argument("--storage-prefix", default="", help="Key prefix within the storage backend.")
    parser.add_argument("--storage-endpoint", default=None, help="S3-compatible endpoint URL.")
    parser.add_argument("--storage-region", default=None, help="S3 region name.")
    parser.add_argument("--storage-profile", default=None, help="S3/boto3 profile name.")
    parser.add_argument("--storage-project", default=None, help="GCS project id.")
    parser.add_argument(
        "--storage-local-root",
        default=".wetrain",
        help="Root used when --storage-backend=local without --storage-root.",
    )
    parser.add_argument(
        "--storage-only",
        action="store_true",
        help="Skip local filesystem scan; require a storage backend.",
    )


def _add_artifact_subcommands(subcommands: argparse._SubParsersAction[Any]) -> None:
    artifacts = subcommands.add_parser("artifacts", help="Inspect local/remote run artifacts.")
    artifact_commands = artifacts.add_subparsers(dest="artifact_command", required=True)

    artifact_list = artifact_commands.add_parser("list", help="List discovered runs.")
    artifact_list.add_argument("--root", default="artifacts", help="Artifact root to inspect.")
    _add_storage_scan_args(artifact_list)
    artifact_list.add_argument("--json", action="store_true", help="Emit JSON instead of a table.")
    artifact_list.set_defaults(handler=handle_artifact_list)

    artifact_index = artifact_commands.add_parser("index", help="Write an artifact-index.json file.")
    artifact_index.add_argument("--root", default="artifacts", help="Artifact root to inspect.")
    _add_storage_scan_args(artifact_index)
    artifact_index.add_argument("--metric", default="loss", help="Metric used to select the best run.")
    artifact_index.add_argument("--direction", choices=["min", "max"], default="min")
    artifact_index.add_argument("--output", default=None, help="Output path. Defaults to ROOT/artifact-index.json.")
    artifact_index.add_argument(
        "--mirror-storage",
        action="store_true",
        help="Also write artifact-index JSON into the configured storage backend.",
    )
    artifact_index.set_defaults(handler=handle_artifact_index)


def _add_dashboard_subcommands(subcommands: argparse._SubParsersAction[Any]) -> None:
    dashboard = subcommands.add_parser("dashboard", help="Export static dashboards from local artifacts.")
    dashboard_commands = dashboard.add_subparsers(dest="dashboard_command", required=True)

    dashboard_export = dashboard_commands.add_parser("export", help="Export a dashboard for one run manifest.")
    dashboard_export.add_argument("--root", default="artifacts", help="Artifact root to inspect.")
    dashboard_export.add_argument("--run", required=True, help="Experiment/run name to export.")
    dashboard_export.add_argument("--metric", default="loss", help="Primary metric for replay charts.")
    dashboard_export.add_argument("--direction", choices=["min", "max"], default="min")
    dashboard_export.add_argument("--output", default=None, help="Output directory. Defaults to RUN_ROOT/dashboard.")
    dashboard_export.add_argument("--json", action="store_true", help="Emit JSON summary.")
    dashboard_export.set_defaults(handler=handle_dashboard_export)

    dashboard_compare = dashboard_commands.add_parser("compare", help="Export a multi-run comparison dashboard.")
    dashboard_compare.add_argument("--root", default="artifacts", help="Artifact root to inspect.")
    dashboard_compare.add_argument("--runs", default=None, help="Comma-separated run names. Defaults to all runs.")
    dashboard_compare.add_argument("--metric", default="loss", help="Primary metric for replay charts.")
    dashboard_compare.add_argument("--direction", choices=["min", "max"], default="min")
    dashboard_compare.add_argument("--output", default=None, help="Output directory. Defaults to ROOT/dashboard.")
    dashboard_compare.add_argument("--json", action="store_true", help="Emit JSON summary.")
    dashboard_compare.set_defaults(handler=handle_dashboard_compare)
    dashboard_serve = dashboard_commands.add_parser("serve", help="Start a live-reload file server for a dashboard directory.")
    dashboard_serve.add_argument("--root", default="artifacts", help="Artifact root to inspect.")
    dashboard_serve.add_argument("--directory", default=None, help="Dashboard directory to serve. Defaults to ROOT/dashboard.")
    dashboard_serve.add_argument("--port", type=int, default=8080, help="HTTP server port.")
    dashboard_serve.add_argument("--no-browser", action="store_true", help="Do not open the browser automatically.")
    dashboard_serve.set_defaults(handler=handle_dashboard_serve)


def _add_memory_subcommands(subcommands: argparse._SubParsersAction[Any]) -> None:
    memory = subcommands.add_parser("memory", help="Export and query experiment memory (local and/or storage).")
    memory_commands = memory.add_subparsers(dest="memory_command", required=True)

    memory_graph = memory_commands.add_parser("graph", help="Build a memory graph JSON file for one run.")
    memory_graph.add_argument("--root", default="artifacts", help="Artifact root to inspect.")
    memory_graph.add_argument("--run", required=True, help="Experiment/run name.")
    _add_storage_scan_args(memory_graph)
    memory_graph.add_argument("--output", default=None, help="Output path. Defaults to RUN_ROOT/memory/graph.json.")
    memory_graph.add_argument("--json", action="store_true", help="Emit JSON summary.")
    memory_graph.set_defaults(handler=handle_memory_graph)

    memory_export = memory_commands.add_parser("export", help="Export memory graph to Cypher and vector JSONL.")
    memory_export.add_argument("--root", default="artifacts", help="Artifact root to inspect.")
    memory_export.add_argument("--run", required=True, help="Experiment/run name.")
    _add_storage_scan_args(memory_export)
    memory_export.add_argument("--output", default=None, help="Output directory. Defaults to RUN_ROOT/external.")
    memory_export.add_argument("--json", action="store_true", help="Emit JSON summary.")
    memory_export.set_defaults(handler=handle_memory_export)

    memory_dashboard = memory_commands.add_parser("dashboard", help="Export an interactive memory graph dashboard.")
    memory_dashboard.add_argument("--root", default="artifacts", help="Artifact root to inspect.")
    memory_dashboard.add_argument("--run", required=True, help="Experiment/run name.")
    _add_storage_scan_args(memory_dashboard)
    memory_dashboard.add_argument("--output", default=None, help="Output directory. Defaults to RUN_ROOT/memory-dashboard.")
    memory_dashboard.add_argument("--json", action="store_true", help="Emit JSON summary.")
    memory_dashboard.set_defaults(handler=handle_memory_dashboard)

    memory_index = memory_commands.add_parser("index", help="Index memory graph into a local SQLite store.")
    memory_index.add_argument("--root", default="artifacts", help="Artifact root to inspect.")
    memory_index.add_argument("--run", required=True, help="Experiment/run name.")
    _add_storage_scan_args(memory_index)
    memory_index.add_argument("--output", default=None, help="SQLite path. Defaults to RUN_ROOT/memory-store.sqlite.")
    memory_index.add_argument(
        "--mirror-storage",
        action="store_true",
        help="Also upload the SQLite file to storage as {run}/memory-store.sqlite.",
    )
    memory_index.add_argument("--json", action="store_true", help="Emit JSON summary.")
    memory_index.set_defaults(handler=handle_memory_index)

    memory_search = memory_commands.add_parser("search", help="Search indexed memory vector documents.")
    memory_search.add_argument("query", help="Text query to search.")
    memory_search.add_argument("--store", required=True, help="SQLite memory store path.")
    memory_search.add_argument(
        "--run",
        default=None,
        help="Experiment name used to pull {run}/memory-store.sqlite when --store is missing.",
    )
    _add_storage_scan_args(memory_search)
    memory_search.add_argument("--limit", type=int, default=10, help="Maximum number of documents.")
    memory_search.add_argument("--json", action="store_true", help="Emit JSON summary.")
    memory_search.set_defaults(handler=handle_memory_search)


def _add_spec_subcommands(subcommands: argparse._SubParsersAction[Any]) -> None:
    spec = subcommands.add_parser("spec", help="Run or search serialized torch execution specs.")
    spec_commands = spec.add_subparsers(dest="spec_command", required=True)

    spec_run = spec_commands.add_parser("run", help="Run a torch execution spec JSON file.")
    spec_run.add_argument("path", help="Path to a TorchExecutionSpec JSON file.")
    spec_run.add_argument("--json", action="store_true", help="Emit JSON summary.")
    _add_tracking_args(spec_run)
    spec_run.set_defaults(handler=handle_spec_run)

    spec_search = spec_commands.add_parser("search", help="Run a small spec search over learning rates.")
    spec_search.add_argument("path", help="Path to a TorchExecutionSpec JSON file.")
    spec_search.add_argument("--lrs", required=True, help="Comma-separated learning rates, for example 0.001,0.01.")
    spec_search.add_argument("--metric", default="loss")
    spec_search.add_argument("--direction", choices=["min", "max"], default="min")
    spec_search.add_argument("--json", action="store_true", help="Emit JSON summary.")
    spec_search.set_defaults(handler=handle_spec_search)


def _add_research_subcommands(subcommands: argparse._SubParsersAction[Any]) -> None:
    research = subcommands.add_parser("research", help="Run local auto-research loops.")
    research_commands = research.add_subparsers(dest="research_command", required=True)

    ablate = research_commands.add_parser("ablate", help="Plan, execute or analyze a paired ablation request.")
    ablate.add_argument("--request", required=True, help="JSON ablation study specification.")
    mode = ablate.add_mutually_exclusive_group()
    mode.add_argument("--runner", help="Training callable module:function or file.py:function accepting a ResearchProposal.")
    mode.add_argument("--results", help="Existing study report or JSON array of ResearchRunResult records.")
    ablate.add_argument("--markdown", action="store_true", help="Render analyzed results as Chinese Markdown.")
    ablate.set_defaults(handler=handle_research_ablate)

    research_run = research_commands.add_parser("run", help="Run an auto-research factory.")
    research_run.add_argument(
        "--factory",
        required=True,
        help=(
            "Factory callable as module:function or /path/to/file.py:function. It must return an "
            "AutoResearchLoop or (question, proposals, runner[, proposal_generator])."
        ),
    )
    research_run.add_argument("--root", default="artifacts", help="Artifact root for research reports.")
    research_run.add_argument("--name", default="auto-research", help="Research run name.")
    research_run.add_argument("--rounds", type=int, default=None, help="Override max research rounds.")
    research_run.add_argument("--json", action="store_true", help="Emit JSON summary.")
    _add_tracking_args(research_run)
    research_run.set_defaults(handler=handle_research_run)


def _add_readiness_subcommands(subcommands: argparse._SubParsersAction[Any]) -> None:
    readiness = subcommands.add_parser("readiness", help="Run production readiness checks.")
    readiness_commands = readiness.add_subparsers(dest="readiness_command", required=True)

    readiness_artifact = readiness_commands.add_parser("artifact", help="Check one local run artifact manifest.")
    readiness_artifact.add_argument("--root", default="artifacts", help="Artifact root to inspect.")
    readiness_artifact.add_argument("--run", required=True, help="Experiment/run name.")
    readiness_artifact.add_argument("--json", action="store_true", help="Emit JSON summary.")
    readiness_artifact.set_defaults(handler=handle_readiness_artifact)

    readiness_soak = readiness_commands.add_parser("soak", help="Run a synthetic bridge soak test.")
    readiness_soak.add_argument("--root", default="artifacts", help="Artifact root for the generated soak run.")
    readiness_soak.add_argument("--name", default="wetrain-soak", help="Experiment/run name.")
    readiness_soak.add_argument("--steps", type=int, default=1000, help="Number of synthetic steps to run.")
    readiness_soak.add_argument("--event-max-events", type=int, default=500, help="Bounded event-log retention.")
    readiness_soak.add_argument("--history-max-points", type=int, default=500, help="Bounded state-history retention.")
    readiness_soak.add_argument("--json", action="store_true", help="Emit JSON summary.")
    readiness_soak.set_defaults(handler=handle_readiness_soak)

    readiness_workload = readiness_commands.add_parser("workload", help="Run a workload-provided bridge soak test.")
    readiness_workload.add_argument(
        "--factory",
        required=True,
        help="Factory callable as module:function or /path/to/file.py:function. It must return (experiment, step_fn).",
    )
    readiness_workload.add_argument("--root", default="artifacts", help="Artifact root for the generated soak run.")
    readiness_workload.add_argument("--name", default=None, help="Experiment/run name. Defaults to factory experiment name.")
    readiness_workload.add_argument("--steps", type=int, default=None, help="Number of workload steps to run.")
    readiness_workload.add_argument("--event-max-events", type=int, default=500, help="Bounded event-log retention.")
    readiness_workload.add_argument("--history-max-points", type=int, default=500, help="Bounded state-history retention.")
    readiness_workload.add_argument("--json", action="store_true", help="Emit JSON summary.")
    _add_tracking_args(readiness_workload)
    readiness_workload.set_defaults(handler=handle_readiness_workload)

    readiness_batch = readiness_commands.add_parser("batch", help="Run a batch bridge validation suite.")
    readiness_batch.add_argument("--root", default="artifacts", help="Artifact root for generated validation runs.")
    readiness_batch.add_argument("--name", default="wetrain-validation", help="Validation suite name prefix.")
    readiness_batch.add_argument("--smoke-steps", type=int, default=30, help="Steps for the smoke soak case.")
    readiness_batch.add_argument("--retention-steps", type=int, default=80, help="Steps for the retention pressure case.")
    readiness_batch.add_argument("--effectiveness-steps", type=int, default=18, help="Steps for the agent effectiveness case.")
    readiness_batch.add_argument("--event-max-events", type=int, default=80, help="Bounded event-log retention.")
    readiness_batch.add_argument("--history-max-points", type=int, default=30, help="Bounded state-history retention.")
    readiness_batch.add_argument(
        "--retention-event-max-events",
        type=int,
        default=16,
        help="Event-log retention for the retention pressure case.",
    )
    readiness_batch.add_argument(
        "--retention-history-max-points",
        type=int,
        default=8,
        help="State-history retention for the retention pressure case.",
    )
    readiness_batch.add_argument(
        "--min-relative-improvement",
        type=float,
        default=0.10,
        help="Minimum relative improvement required in the agent effectiveness case.",
    )
    readiness_batch.add_argument("--json", action="store_true", help="Emit JSON summary.")
    readiness_batch.set_defaults(handler=handle_readiness_batch)


def _add_track_subcommands(subcommands: argparse._SubParsersAction[Any]) -> None:
    track = subcommands.add_parser("track", help="Run training with external metric tracking.")
    track_commands = track.add_subparsers(dest="track_command", required=True)

    track_run = track_commands.add_parser("run", help="Run a factory with WandB/SwanLab/TensorBoard tracking.")
    track_run.add_argument(
        "--factory",
        required=True,
        help="Factory callable as module:function or /path/to/file.py:function. It must return (experiment, step_fn).",
    )
    track_run.add_argument("--root", default="artifacts", help="Artifact root for the run.")
    track_run.add_argument("--name", default=None, help="Experiment/run name. Defaults to factory experiment name.")
    track_run.add_argument("--steps", type=int, default=None, help="Number of steps to run.")
    track_run.add_argument("--json", action="store_true", help="Emit JSON summary.")
    _add_tracking_args(track_run)
    track_run.set_defaults(handler=handle_track_run)


def _add_serve_subcommand(subcommands: argparse._SubParsersAction[Any]) -> None:
    serve = subcommands.add_parser("serve", help="Start the WeTrain FastAPI server.")
    serve.add_argument("--host", default="127.0.0.1", help="Server host.")
    serve.add_argument("--port", type=int, default=8000, help="Server port.")
    serve.add_argument("--reload", action="store_true", help="Enable auto-reload for development.")
    serve.add_argument("--workers", type=int, default=1, help="Number of worker processes.")
    serve.set_defaults(handler=handle_serve)
