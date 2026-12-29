from __future__ import annotations

# ruff: noqa: F401
import pytest

pytestmark = pytest.mark.integration

import json
import shutil
import time
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from wetrain import (
    AdapterSpec,
    AdaptiveLRAgent,
    AdaptiveSearchConfig,
    AgentDecision,
    AgentPlanBundle,
    AgentProposal,
    ArtifactRegistry,
    AsyncAgentConfig,
    CheckpointManager,
    CurriculumAgent,
    DashboardExporter,
    DashboardSnapshot,
    DeepSpeedLaunchConfig,
    DeferLowPriorityStrategy,
    DistributedRunResult,
    EventLog,
    EventLogConfig,
    ExecutionConfig,
    Experiment,
    ExperimentMemory,
    FreezeModuleAgent,
    Goal,
    Graph,
    GraphNode,
    HardSampleMiningAgent,
    HumanSupervisor,
    InjectLoRAAgent,
    InterventionPolicy,
    LLMAdvisorAgent,
    LoRALinear,
    MemoryAgent,
    MemoryGraph,
    MemoryGraphExporter,
    MergeSameActionStrategy,
    MultiRunDashboardExporter,
    RecoveryAgent,
    RemoveLoRAAgent,
    ReplayComparison,
    ReplayEngine,
    ReplayFrame,
    ReportAgent,
    RollbackPolicy,
    Runtime,
    RuntimeAgentCoordinator,
    RuntimeAgentIntent,
    RuntimeBlackboard,
    RuntimeConflict,
    SchedulerGammaAgent,
    SearchResult,
    SearchSpace,
    SQLiteMemoryStore,
    StateHistoryConfig,
    SwitchOptimizerAgent,
    TorchExecutionSpec,
    TorchExperiment,
    TorchrunLaunchConfig,
    TorchSchedulerSpec,
    TrainingState,
    UnfreezeModuleAgent,
    build_components_from_spec,
    build_scheduler_from_spec,
    deepspeed_command,
    experiment_from_spec,
    run_adaptive_spec_search,
    run_distributed_spec,
    run_spec,
    run_spec_search,
    torchrun_command,
)
from wetrain.cli import main as wetrain_cli


class TestArtifactsCliMemoryFlow(unittest.TestCase):
    def test_experiment_writes_artifact_manifest(self) -> None:
        artifacts = Path("artifacts/manifest-test")
        if artifacts.exists():
            shutil.rmtree(artifacts)

        def step_fn(ctx):
            return {"metrics": {"loss": float(2 - ctx.state.step)}}

        result = (
            Experiment("manifest-test")
            .artifacts("artifacts")
            .model("counter_model", value=0)
            .optimizer("sgd", learning_rate=0.1)
            .goal(primary_metric="loss", direction="min", target=0.0, max_steps=2)
            .agent(MemoryAgent())
            .agent(ReportAgent())
            .runtime(step_fn)
            .run()
        )
        manifest_path = Path("artifacts/manifest-test/manifest.json")
        self.assertTrue(manifest_path.exists())
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertEqual(manifest["experiment"], "manifest-test")
        self.assertEqual(manifest["status"], result.state.status)
        self.assertEqual(manifest["artifacts"]["root"], "artifacts/manifest-test")
        memory_records = Path("artifacts/manifest-test/memory/records.jsonl").read_text(encoding="utf-8").splitlines()
        self.assertEqual(manifest["artifacts"]["memory_records"], len(memory_records))
        self.assertGreaterEqual(manifest["artifacts"]["memory_records"], 2)
        self.assertIsNotNone(manifest["artifacts"]["latest_checkpoint"])
        self.assertIsNotNone(manifest["artifacts"]["report"])
        self.assertEqual(result.graph.get("artifact_manifest").config["path"], str(manifest_path))

    def test_artifact_registry_discovers_runs_and_best_metric(self) -> None:
        artifacts = Path("artifacts/registry-test")
        if artifacts.exists():
            shutil.rmtree(artifacts)

        def make_run(name: str, base_loss: float) -> None:
            def step_fn(ctx):
                return {"metrics": {"loss": base_loss / float(ctx.state.step + 1)}}

            (
                Experiment(name)
                .artifacts(artifacts)
                .model("counter_model", value=0)
                .optimizer("sgd", learning_rate=0.1)
                .goal(primary_metric="loss", direction="min", target=0.0, max_steps=2)
                .agent(MemoryAgent())
                .runtime(step_fn)
                .run()
            )

        make_run("registry-a", 3.0)
        make_run("registry-b", 1.0)
        registry = ArtifactRegistry(artifacts)
        summaries = registry.summaries()
        self.assertEqual([summary["experiment"] for summary in summaries], ["registry-a", "registry-b"])
        self.assertEqual(registry.get("registry-a").status, "max_steps_reached")
        best = registry.best("loss", direction="min")
        self.assertIsNotNone(best)
        self.assertEqual(best.experiment, "registry-b")
        self.assertEqual(best.artifact_path("memory_path"), Path("artifacts/registry-test/registry-b/memory/records.jsonl"))

    def test_artifact_registry_discovers_sidecar_artifacts(self) -> None:
        artifacts = Path("artifacts/registry-sidecar-test")
        if artifacts.exists():
            shutil.rmtree(artifacts)

        def step_fn(ctx):
            return {"metrics": {"loss": 1.0 / float(ctx.state.step + 1)}}

        result = (
            Experiment("registry-sidecar-test")
            .artifacts(artifacts)
            .model("counter_model", value=0)
            .optimizer("sgd", learning_rate=0.1)
            .goal(primary_metric="loss", direction="min", target=0.0, max_steps=1)
            .agent(MemoryAgent())
            .runtime(step_fn)
            .run()
        )
        run_root = artifacts / "registry-sidecar-test"
        (run_root / "execution_spec.json").write_text(json.dumps({"experiment": result.state.status}), encoding="utf-8")
        (run_root / "dashboard").mkdir(parents=True, exist_ok=True)
        (run_root / "dashboard" / "dashboard.json").write_text("{}", encoding="utf-8")
        (run_root / "dashboard" / "dashboard.html").write_text("<html></html>", encoding="utf-8")
        (run_root / "memory").mkdir(parents=True, exist_ok=True)
        (run_root / "memory" / "graph.json").write_text("{}", encoding="utf-8")
        (run_root / "memory-dashboard").mkdir(parents=True, exist_ok=True)
        (run_root / "memory-dashboard" / "memory-graph-dashboard.json").write_text("{}", encoding="utf-8")
        (run_root / "memory-dashboard" / "memory-graph-dashboard.html").write_text("<html></html>", encoding="utf-8")
        (run_root / "external").mkdir(parents=True, exist_ok=True)
        (run_root / "external" / "graph.cypher").write_text("// graph", encoding="utf-8")
        (run_root / "external" / "vector-documents.jsonl").write_text("", encoding="utf-8")

        run = ArtifactRegistry(artifacts).get("registry-sidecar-test")
        self.assertIsNotNone(run)
        self.assertEqual(run.artifact_path("execution_spec"), run_root / "execution_spec.json")
        self.assertEqual(run.artifact_path("dashboard_json"), run_root / "dashboard" / "dashboard.json")
        self.assertEqual(run.artifact_path("memory_graph"), run_root / "memory" / "graph.json")
        self.assertEqual(
            run.artifact_path("memory_graph_dashboard_json"),
            run_root / "memory-dashboard" / "memory-graph-dashboard.json",
        )
        discovered = run.discovered_artifacts()
        self.assertEqual(discovered["dashboard_html"], str(run_root / "dashboard" / "dashboard.html"))
        self.assertEqual(
            discovered["memory_graph_dashboard_html"],
            str(run_root / "memory-dashboard" / "memory-graph-dashboard.html"),
        )
        summary = run.summary()
        self.assertIn("execution_spec", summary["discovered_artifacts"])

    def test_artifact_registry_exports_dashboard_ready_index(self) -> None:
        artifacts = Path("artifacts/registry-index-test")
        if artifacts.exists():
            shutil.rmtree(artifacts)

        def make_run(name: str, loss: float) -> None:
            def step_fn(ctx):
                return {"metrics": {"loss": loss}}

            (
                Experiment(name)
                .artifacts(artifacts)
                .model("counter_model", value=0)
                .optimizer("sgd", learning_rate=0.1)
                .goal(primary_metric="loss", direction="min", target=0.0, max_steps=1)
                .runtime(step_fn)
                .run()
            )

        make_run("registry-index-slow", 0.8)
        make_run("registry-index-fast", 0.2)
        fast_root = artifacts / "registry-index-fast"
        (fast_root / "dashboard").mkdir(parents=True, exist_ok=True)
        (fast_root / "dashboard" / "dashboard.json").write_text("{}", encoding="utf-8")

        registry = ArtifactRegistry(artifacts)
        index = registry.index(metric="loss", direction="min")
        self.assertEqual(index["run_count"], 2)
        self.assertEqual(index["best_run"]["experiment"], "registry-index-fast")
        fast_summary = [run for run in index["runs"] if run["experiment"] == "registry-index-fast"][0]
        self.assertIn("dashboard_json", fast_summary["discovered_artifacts"])

        index_path = registry.export_index(metric="loss", direction="min")
        self.assertTrue(index_path.exists())
        payload = json.loads(index_path.read_text(encoding="utf-8"))
        self.assertEqual(payload["best_run"]["experiment"], "registry-index-fast")

    def test_cli_lists_artifacts_and_exports_index(self) -> None:
        artifacts = Path("artifacts/cli-artifacts-test")
        if artifacts.exists():
            shutil.rmtree(artifacts)

        def step_fn(ctx):
            return {"metrics": {"loss": 0.4}}

        (
            Experiment("cli-artifacts-run")
            .artifacts(artifacts)
            .model("counter_model", value=0)
            .optimizer("sgd", learning_rate=0.1)
            .goal(primary_metric="loss", direction="min", target=0.0, max_steps=1)
            .runtime(step_fn)
            .run()
        )

        output = StringIO()
        with redirect_stdout(output):
            exit_code = wetrain_cli(["artifacts", "list", "--root", str(artifacts), "--json"])
        self.assertEqual(exit_code, 0)
        payload = json.loads(output.getvalue())
        self.assertEqual(payload[0]["experiment"], "cli-artifacts-run")

        output = StringIO()
        with redirect_stdout(output):
            exit_code = wetrain_cli(["artifacts", "index", "--root", str(artifacts)])
        self.assertEqual(exit_code, 0)
        index_path = Path(output.getvalue().strip())
        self.assertTrue(index_path.exists())
        self.assertEqual(json.loads(index_path.read_text(encoding="utf-8"))["run_count"], 1)

    def test_cli_exports_run_and_multi_run_dashboards(self) -> None:
        artifacts = Path("artifacts/cli-dashboard-test")
        if artifacts.exists():
            shutil.rmtree(artifacts)

        def build_run(name: str, start: float) -> None:
            def step_fn(ctx):
                return {"metrics": {"loss": start - float(ctx.state.step)}}

            (
                Experiment(name)
                .artifacts(artifacts)
                .model("counter_model", value=0)
                .optimizer("sgd", learning_rate=0.1)
                .goal(primary_metric="loss", direction="min", target=0.0, max_steps=2)
                .agent(MemoryAgent())
                .runtime(step_fn)
                .run()
            )

        build_run("cli-dashboard-a", 3.0)
        build_run("cli-dashboard-b", 2.0)

        output = StringIO()
        with redirect_stdout(output):
            exit_code = wetrain_cli(
                [
                    "dashboard",
                    "export",
                    "--root",
                    str(artifacts),
                    "--run",
                    "cli-dashboard-a",
                    "--json",
                ]
            )
        self.assertEqual(exit_code, 0)
        export_payload = json.loads(output.getvalue())
        dashboard_json = Path(export_payload["json_path"])
        dashboard_html = Path(export_payload["html_path"])
        self.assertTrue(dashboard_json.exists())
        self.assertTrue(dashboard_html.exists())
        dashboard_payload = json.loads(dashboard_json.read_text(encoding="utf-8"))
        self.assertEqual(dashboard_payload["experiment"], "cli-dashboard-a")
        self.assertGreater(dashboard_payload["replay"]["frame_count"], 0)
        self.assertGreaterEqual(len(dashboard_payload["events"]), 1)

        output = StringIO()
        with redirect_stdout(output):
            exit_code = wetrain_cli(["dashboard", "compare", "--root", str(artifacts), "--json"])
        self.assertEqual(exit_code, 0)
        compare_payload = json.loads(output.getvalue())
        runs_json = Path(compare_payload["json_path"])
        runs_html = Path(compare_payload["html_path"])
        self.assertTrue(runs_json.exists())
        self.assertTrue(runs_html.exists())
        runs_payload = json.loads(runs_json.read_text(encoding="utf-8"))
        self.assertEqual(runs_payload["run_count"], 2)
        self.assertEqual(len(runs_payload["runs"]), 2)

    def test_cli_exports_and_indexes_memory_graph(self) -> None:
        artifacts = Path("artifacts/cli-memory-test")
        if artifacts.exists():
            shutil.rmtree(artifacts)

        def step_fn(ctx):
            return {"metrics": {"loss": float(4 - ctx.state.step)}}

        (
            Experiment("cli-memory-run")
            .artifacts(artifacts)
            .model("counter_model", value=0)
            .optimizer("sgd", learning_rate=0.1)
            .goal(primary_metric="loss", direction="min", target=0.0, max_steps=2)
            .agent(MemoryAgent())
            .runtime(step_fn)
            .run()
        )

        output = StringIO()
        with redirect_stdout(output):
            exit_code = wetrain_cli(
                ["memory", "graph", "--root", str(artifacts), "--run", "cli-memory-run", "--json"]
            )
        self.assertEqual(exit_code, 0)
        graph_payload = json.loads(output.getvalue())
        graph_path = Path(graph_payload["graph_path"])
        self.assertTrue(graph_path.exists())
        self.assertGreater(graph_payload["node_count"], 0)
        self.assertGreater(graph_payload["edge_count"], 0)

        output = StringIO()
        with redirect_stdout(output):
            exit_code = wetrain_cli(
                ["memory", "export", "--root", str(artifacts), "--run", "cli-memory-run", "--json"]
            )
        self.assertEqual(exit_code, 0)
        export_payload = json.loads(output.getvalue())
        self.assertTrue(Path(export_payload["cypher_path"]).exists())
        vector_path = Path(export_payload["vector_documents_path"])
        self.assertTrue(vector_path.exists())
        self.assertIn("loss", vector_path.read_text(encoding="utf-8"))

        output = StringIO()
        with redirect_stdout(output):
            exit_code = wetrain_cli(
                ["memory", "index", "--root", str(artifacts), "--run", "cli-memory-run", "--json"]
            )
        self.assertEqual(exit_code, 0)
        index_payload = json.loads(output.getvalue())
        store_path = Path(index_payload["store_path"])
        self.assertTrue(store_path.exists())
        self.assertGreater(index_payload["document_count"], 0)

        output = StringIO()
        with redirect_stdout(output):
            exit_code = wetrain_cli(["memory", "search", "loss", "--store", str(store_path), "--limit", "3", "--json"])
        self.assertEqual(exit_code, 0)
        search_payload = json.loads(output.getvalue())
        self.assertGreaterEqual(len(search_payload), 1)
        self.assertTrue(any("loss" in item["text"] for item in search_payload))

        output = StringIO()
        with redirect_stdout(output):
            exit_code = wetrain_cli(
                ["memory", "dashboard", "--root", str(artifacts), "--run", "cli-memory-run", "--json"]
            )
        self.assertEqual(exit_code, 0)
        dashboard_payload = json.loads(output.getvalue())
        dashboard_json = Path(dashboard_payload["json_path"])
        dashboard_html = Path(dashboard_payload["html_path"])
        self.assertTrue(dashboard_json.exists())
        self.assertTrue(dashboard_html.exists())
        html = dashboard_html.read_text(encoding="utf-8")
        self.assertIn("WeTrain Memory Atlas", html)
        self.assertIn("graphSearch", html)
        self.assertIn("wetrain-memory-graph-data", html)

    def test_experiment_memory_builds_graph_view(self) -> None:
        artifacts = Path("artifacts/memory-graph-test")
        if artifacts.exists():
            shutil.rmtree(artifacts)

        def step_fn(ctx):
            return {"metrics": {"loss": float(3 - ctx.state.step)}}

        (
            Experiment("memory-graph-test")
            .artifacts("artifacts")
            .model("counter_model", value=0)
            .optimizer("sgd", learning_rate=0.1)
            .goal(primary_metric="loss", direction="min", target=0.0, max_steps=2)
            .agent(MemoryAgent())
            .runtime(step_fn)
            .run()
        )
        memory = ExperimentMemory(Path("artifacts/memory-graph-test/memory/records.jsonl"))
        graph = memory.graph(experiment="memory-graph-test")
        self.assertIsInstance(graph, MemoryGraph)
        self.assertIn("experiment:memory-graph-test", graph.node_ids("experiment"))
        self.assertIn("experiment:memory-graph-test:step:1", graph.node_ids("step"))
        self.assertIn("experiment:memory-graph-test:step:1:metric:loss", graph.node_ids("metric"))
        self.assertIn("experiment:memory-graph-test:graph:optimizer", graph.node_ids("graph_node"))
        self.assertGreater(len(graph.edges_for("experiment:memory-graph-test", relation="has_step")), 0)
        optimizer_nodes = graph.find_nodes("graph_node", name="optimizer")
        self.assertEqual(len(optimizer_nodes), 1)
        metric_edges = graph.find_edges(
            relation="observed_metric",
            source="experiment:memory-graph-test:step:1",
        )
        self.assertGreater(len(metric_edges), 0)
        metric_neighbors = graph.neighbors(
            "experiment:memory-graph-test:step:1",
            relation="observed_metric",
            direction="out",
        )
        self.assertEqual(metric_neighbors[0].kind, "metric")
        query_nodes = memory.query_graph(experiment="memory-graph-test", kind="metric", name="loss")
        self.assertGreaterEqual(len(query_nodes), 1)
        query_edges = memory.query_graph(experiment="memory-graph-test", relation="contains_graph_node")
        self.assertGreaterEqual(len(query_edges), 1)
        graph_path = memory.save_graph(experiment="memory-graph-test")
        self.assertTrue(graph_path.exists())
        loaded_graph = memory.load_graph(graph_path)
        self.assertIn("experiment:memory-graph-test", loaded_graph.node_ids("experiment"))
        self.assertGreaterEqual(len(loaded_graph.find_edges(relation="observed_metric")), 1)

    def test_memory_graph_exporter_writes_external_graph_and_vector_files(self) -> None:
        artifacts = Path("artifacts/memory-export-test")
        if artifacts.exists():
            shutil.rmtree(artifacts)

        def step_fn(ctx):
            return {"metrics": {"loss": float(4 - ctx.state.step)}}

        (
            Experiment("memory-export-test")
            .artifacts("artifacts")
            .model("counter_model", value=0)
            .optimizer("sgd", learning_rate=0.1)
            .goal(primary_metric="loss", direction="min", target=0.0, max_steps=2)
            .agent(MemoryAgent())
            .runtime(step_fn)
            .run()
        )
        memory = ExperimentMemory(Path("artifacts/memory-export-test/memory/records.jsonl"))
        graph = memory.graph(experiment="memory-export-test")
        export = MemoryGraphExporter(Path("artifacts/memory-export-test/external")).export(graph)

        self.assertTrue(export.cypher_path.exists())
        self.assertTrue(export.vector_documents_path.exists())
        cypher = export.cypher_path.read_text(encoding="utf-8")
        self.assertIn("MERGE (n:WeTrainNode:Experiment", cypher)
        self.assertIn("OBSERVED_METRIC", cypher)
        documents = [
            json.loads(line)
            for line in export.vector_documents_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.assertGreaterEqual(len(documents), len(graph.nodes))
        self.assertTrue(any(document["metadata"]["document_type"] == "memory_graph_node" for document in documents))
        self.assertTrue(any("loss" in document["text"] for document in documents))

    def test_sqlite_memory_store_indexes_graph_and_documents(self) -> None:
        artifacts = Path("artifacts/memory-store-test")
        if artifacts.exists():
            shutil.rmtree(artifacts)

        def step_fn(ctx):
            return {"metrics": {"loss": float(5 - ctx.state.step)}}

        (
            Experiment("memory-store-test")
            .artifacts("artifacts")
            .model("counter_model", value=0)
            .optimizer("sgd", learning_rate=0.1)
            .goal(primary_metric="loss", direction="min", target=0.0, max_steps=2)
            .agent(MemoryAgent())
            .runtime(step_fn)
            .run()
        )
        memory = ExperimentMemory(Path("artifacts/memory-store-test/memory/records.jsonl"))
        graph = memory.graph(experiment="memory-store-test")
        store = SQLiteMemoryStore(Path("artifacts/memory-store-test/memory-store.sqlite"))
        stats = store.upsert_graph(graph)

        self.assertEqual(stats.node_count, len(graph.nodes))
        self.assertEqual(stats.edge_count, len(graph.edges))
        self.assertGreaterEqual(stats.document_count, len(graph.nodes))
        self.assertEqual(store.stats().node_count, len(graph.nodes))
        self.assertEqual(store.nodes(kind="experiment")[0].id, "experiment:memory-store-test")
        self.assertGreaterEqual(len(store.edges(relation="observed_metric")), 1)
        documents = store.search_documents("loss")
        self.assertGreaterEqual(len(documents), 1)
        self.assertTrue(any(document.metadata["document_type"] == "memory_graph_node" for document in documents))
        restored_graph = store.graph()
        self.assertIn("experiment:memory-store-test", restored_graph.node_ids("experiment"))
        self.assertEqual(len(restored_graph.nodes), len(graph.nodes))
        self.assertEqual(len(restored_graph.find_edges(relation="observed_metric")), len(graph.find_edges(relation="observed_metric")))

