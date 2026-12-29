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


class TestReplayDashboardFlow(unittest.TestCase):
    def test_replay_engine_reads_checkpoints_and_memory(self) -> None:
        artifacts = Path("artifacts/replay-test")
        if artifacts.exists():
            shutil.rmtree(artifacts)

        torch.manual_seed(5)
        x = torch.linspace(-1.0, 1.0, 32).unsqueeze(1)
        y = (0.8 * x) + 0.25
        dataloader = DataLoader(TensorDataset(x, y), batch_size=8, shuffle=False)
        model = nn.Linear(1, 1)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.05)

        exp = (
            TorchExperiment("replay-test")
            .artifacts("artifacts")
            .torch(
                model=model,
                optimizer=optimizer,
                dataloader=dataloader,
                loss_fn=nn.MSELoss(),
            )
            .goal(primary_metric="loss", direction="min", target=0.02, max_steps=10)
            .agent(MemoryAgent())
        )
        result = exp.run()
        replay = ReplayEngine(
            checkpoint_manager=exp.artifact_dir.joinpath(exp.name, "checkpoints") and result.backend if False else None,
        )
        runtime_memory = Path("artifacts/replay-test/memory/records.jsonl")
        self.assertTrue(runtime_memory.exists())
        from wetrain import CheckpointManager, ExperimentMemory

        replay = ReplayEngine(
            checkpoint_manager=CheckpointManager(Path("artifacts/replay-test/checkpoints")),
            memory=ExperimentMemory(Path("artifacts/replay-test/memory/records.jsonl")),
        )
        view = replay.timeline(experiment="replay-test")
        self.assertGreater(len(view.steps), 0)
        self.assertGreater(len(view.memory_records), 0)
        best = replay.best_metric("loss", direction="min")
        self.assertIsNotNone(best)

    def test_replay_engine_builds_step_frames_and_metric_series(self) -> None:
        artifacts = Path("artifacts/replay-frame-test")
        if artifacts.exists():
            shutil.rmtree(artifacts)

        torch.manual_seed(13)
        x = torch.linspace(-1.0, 1.0, 24).unsqueeze(1)
        y = (0.7 * x) - 0.1
        dataloader = DataLoader(TensorDataset(x, y), batch_size=6, shuffle=False)
        model = nn.Linear(1, 1)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.04)

        exp = (
            TorchExperiment("replay-frame-test")
            .artifacts("artifacts")
            .torch(
                model=model,
                optimizer=optimizer,
                dataloader=dataloader,
                loss_fn=nn.MSELoss(),
            )
            .goal(primary_metric="loss", direction="min", target=0.02, max_steps=5)
            .agent(MemoryAgent())
        )
        exp.run()

        replay = ReplayEngine(
            checkpoint_manager=CheckpointManager(Path("artifacts/replay-frame-test/checkpoints")),
            memory=ExperimentMemory(Path("artifacts/replay-frame-test/memory/records.jsonl")),
        )
        frames = replay.frames(experiment="replay-frame-test")
        self.assertGreater(len(frames), 0)
        self.assertIsInstance(frames[0], ReplayFrame)
        self.assertEqual(frames[0].step, 1)
        self.assertIsNotNone(frames[0].state)
        self.assertIsNotNone(frames[0].graph)
        self.assertGreaterEqual(len(frames[0].memory_records or []), 1)

        series = replay.metric_series("loss", experiment="replay-frame-test")
        self.assertEqual(len(series), len(frames))
        self.assertEqual(series[0][0], 1)
        self.assertIsInstance(series[0][1], float)

    def test_replay_comparison_summarizes_runs(self) -> None:
        for name in ["compare-slow", "compare-fast"]:
            artifacts = Path(f"artifacts/{name}")
            if artifacts.exists():
                shutil.rmtree(artifacts)

        def build_run(name: str, lr: float) -> ReplayEngine:
            torch.manual_seed(23)
            x = torch.linspace(-1.0, 1.0, 32).unsqueeze(1)
            y = (0.8 * x) + 0.1
            dataloader = DataLoader(TensorDataset(x, y), batch_size=8, shuffle=False)
            model = nn.Linear(1, 1)
            optimizer = torch.optim.SGD(model.parameters(), lr=lr)
            (
                TorchExperiment(name)
                .artifacts("artifacts")
                .torch(
                    model=model,
                    optimizer=optimizer,
                    dataloader=dataloader,
                    loss_fn=nn.MSELoss(),
                )
                .goal(primary_metric="loss", direction="min", target=0.01, max_steps=6)
                .agent(MemoryAgent())
                .run()
            )
            return ReplayEngine(
                checkpoint_manager=CheckpointManager(Path(f"artifacts/{name}/checkpoints")),
                memory=ExperimentMemory(Path(f"artifacts/{name}/memory/records.jsonl")),
            )

        comparison = ReplayComparison(
            {
                "compare-slow": build_run("compare-slow", 0.005),
                "compare-fast": build_run("compare-fast", 0.08),
            }
        )
        table = comparison.metric_table("loss", direction="min")
        self.assertEqual([item.label for item in table], ["compare-slow", "compare-fast"])
        self.assertEqual(table[0].delta_from_baseline, 0.0)
        self.assertIsNotNone(table[1].delta_from_baseline)
        best = comparison.best_run("loss", direction="min")
        self.assertIsNotNone(best)
        self.assertEqual(best.label, "compare-fast")

    def test_dashboard_exporter_writes_run_snapshot(self) -> None:
        artifacts = Path("artifacts/dashboard-export-test")
        if artifacts.exists():
            shutil.rmtree(artifacts)

        torch.manual_seed(31)
        x = torch.linspace(-1.0, 1.0, 24).unsqueeze(1)
        y = (0.7 * x) + 0.1
        dataloader = DataLoader(TensorDataset(x, y), batch_size=6, shuffle=False)
        model = nn.Linear(1, 1)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.04)

        exp = (
            TorchExperiment("dashboard-export-test")
            .artifacts("artifacts")
            .torch(
                model=model,
                optimizer=optimizer,
                dataloader=dataloader,
                loss_fn=nn.MSELoss(),
            )
            .goal(primary_metric="loss", direction="min", target=0.02, max_steps=4)
            .agent(MemoryAgent())
        )
        result = exp.run()
        replay = ReplayEngine(
            checkpoint_manager=CheckpointManager(Path("artifacts/dashboard-export-test/checkpoints")),
            memory=ExperimentMemory(Path("artifacts/dashboard-export-test/memory/records.jsonl")),
        )
        memory_graph = replay.memory.graph(experiment="dashboard-export-test")
        snapshot = DashboardSnapshot.from_result(
            "dashboard-export-test",
            result,
            replay=replay,
            primary_metric="loss",
            memory_graph=memory_graph,
        )
        export = DashboardExporter(Path("artifacts/dashboard-export-test/dashboard")).export(snapshot)

        self.assertTrue(export.json_path.exists())
        self.assertTrue(export.html_path.exists())
        payload = json.loads(export.json_path.read_text(encoding="utf-8"))
        self.assertEqual(payload["experiment"], "dashboard-export-test")
        self.assertEqual(payload["state"]["status"], result.state.status)
        self.assertGreater(payload["replay"]["frame_count"], 0)
        self.assertGreaterEqual(len(payload["memory_graph"]["nodes"]), 1)
        html = export.html_path.read_text(encoding="utf-8")
        self.assertIn("WeTrain Dashboard", html)
        self.assertIn("wetrain-dashboard-data", html)
        self.assertIn("eventKind", html)
        self.assertIn("metricChart", html)
        self.assertIn("drawMetricSeries", html)

    def test_multi_run_dashboard_exporter_compares_snapshots(self) -> None:
        artifacts = Path("artifacts/multi-dashboard-test")
        if artifacts.exists():
            shutil.rmtree(artifacts)

        def build_snapshot(name: str, lr: float) -> DashboardSnapshot:
            torch.manual_seed(33)
            x = torch.linspace(-1.0, 1.0, 24).unsqueeze(1)
            y = (0.7 * x) + 0.1
            dataloader = DataLoader(TensorDataset(x, y), batch_size=6, shuffle=False)
            model = nn.Linear(1, 1)
            optimizer = torch.optim.SGD(model.parameters(), lr=lr)
            result = (
                TorchExperiment(name)
                .artifacts("artifacts/multi-dashboard-test")
                .torch(
                    model=model,
                    optimizer=optimizer,
                    dataloader=dataloader,
                    loss_fn=nn.MSELoss(),
                )
                .goal(primary_metric="loss", direction="min", target=0.02, max_steps=4)
                .agent(MemoryAgent())
                .run()
            )
            replay = ReplayEngine(
                checkpoint_manager=CheckpointManager(Path(f"artifacts/multi-dashboard-test/{name}/checkpoints")),
                memory=ExperimentMemory(Path(f"artifacts/multi-dashboard-test/{name}/memory/records.jsonl")),
            )
            return DashboardSnapshot.from_result(name, result, replay=replay, primary_metric="loss")

        export = MultiRunDashboardExporter(Path("artifacts/multi-dashboard-test/dashboard")).export(
            [
                build_snapshot("multi-dashboard-slow", 0.005),
                build_snapshot("multi-dashboard-fast", 0.08),
            ]
        )

        self.assertTrue(export.json_path.exists())
        self.assertTrue(export.html_path.exists())
        payload = json.loads(export.json_path.read_text(encoding="utf-8"))
        self.assertEqual(payload["run_count"], 2)
        self.assertEqual(len(payload["runs"]), 2)
        self.assertIn(payload["best_run"]["experiment"], {"multi-dashboard-slow", "multi-dashboard-fast"})
        html = export.html_path.read_text(encoding="utf-8")
        self.assertIn("WeTrain Multi-Run Dashboard", html)
        self.assertIn("wetrain-runs-dashboard-data", html)
        self.assertIn("runMetricChart", html)

