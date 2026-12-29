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


class TestTorchSpecFlow(unittest.TestCase):
    def test_torch_experiment_exports_serializable_execution_spec(self) -> None:
        torch.manual_seed(73)
        x = torch.linspace(-1.0, 1.0, 12).unsqueeze(1)
        y = (0.4 * x) + 0.05
        dataloader = DataLoader(TensorDataset(x, y), batch_size=3, shuffle=False)
        model = nn.Linear(1, 1)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.02)

        exp = (
            TorchExperiment("spec-export-test")
            .artifacts("artifacts")
            .torch(
                model=model,
                optimizer=optimizer,
                dataloader=dataloader,
                loss_fn=nn.MSELoss(),
                execution=ExecutionConfig(mode="ddp", world_size=2, rank=0),
            )
            .goal(primary_metric="loss", direction="min", target=0.02, max_steps=4)
        )
        spec = exp.export_execution_spec()
        self.assertIsInstance(spec, TorchExecutionSpec)
        payload = spec.to_dict()
        self.assertEqual(payload["experiment_name"], "spec-export-test")
        self.assertEqual(payload["execution"]["world_size"], 2)
        self.assertEqual(payload["dataset"]["batch_size"], 3)
        self.assertIn("inputs", payload["dataset"]["tensors"])

    def test_torch_execution_spec_rebuilds_components(self) -> None:
        torch.manual_seed(79)
        x = torch.linspace(-1.0, 1.0, 10).unsqueeze(1)
        y = (0.6 * x) + 0.2
        dataloader = DataLoader(TensorDataset(x, y), batch_size=5, shuffle=False)
        model = nn.Linear(1, 1)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.03)
        exp = (
            TorchExperiment("spec-rebuild-test")
            .artifacts("artifacts")
            .torch(
                model=model,
                optimizer=optimizer,
                dataloader=dataloader,
                loss_fn=nn.MSELoss(),
            )
            .goal(primary_metric="loss", direction="min", target=0.02, max_steps=3)
        )
        spec = exp.export_execution_spec()
        components = build_components_from_spec(spec)
        self.assertIsInstance(components.model, nn.Linear)
        self.assertIsInstance(components.loss_fn, nn.MSELoss)
        self.assertEqual(components.dataloader.batch_size, 5)
        batch_inputs, batch_targets = next(iter(components.dataloader))
        self.assertEqual(tuple(batch_inputs.shape), (5, 1))
        self.assertEqual(tuple(batch_targets.shape), (5, 1))

    def test_torch_execution_spec_rebuilds_common_regression_losses(self) -> None:
        torch.manual_seed(85)
        x = torch.linspace(-1.0, 1.0, 10).unsqueeze(1)
        y = (0.6 * x) + 0.2
        loss_cases = [
            (nn.L1Loss(reduction="sum"), nn.L1Loss, {"reduction": "sum"}),
            (nn.SmoothL1Loss(beta=0.25, reduction="mean"), nn.SmoothL1Loss, {"beta": 0.25}),
            (nn.HuberLoss(delta=0.75, reduction="mean"), nn.HuberLoss, {"delta": 0.75}),
        ]

        for loss_fn, expected_type, expected_kwargs in loss_cases:
            with self.subTest(loss=loss_fn.__class__.__name__):
                dataloader = DataLoader(TensorDataset(x, y), batch_size=5, shuffle=False)
                model = nn.Linear(1, 1)
                optimizer = torch.optim.SGD(model.parameters(), lr=0.03)
                exp = (
                    TorchExperiment(f"spec-{loss_fn.__class__.__name__.lower()}-rebuild-test")
                    .artifacts("artifacts")
                    .torch(
                        model=model,
                        optimizer=optimizer,
                        dataloader=dataloader,
                        loss_fn=loss_fn,
                    )
                    .goal(primary_metric="loss", direction="min", target=0.02, max_steps=1)
                )
                spec = exp.export_execution_spec()
                components = build_components_from_spec(spec)

                self.assertIsInstance(components.loss_fn, expected_type)
                for key, value in expected_kwargs.items():
                    self.assertEqual(getattr(components.loss_fn, key), value)

    def test_torch_execution_spec_rebuilds_bce_with_logits_loss_tensor_kwargs(self) -> None:
        torch.manual_seed(87)
        x = torch.randn(8, 2)
        y = torch.tensor([[0.0], [1.0], [1.0], [0.0], [1.0], [0.0], [0.0], [1.0]])
        dataloader = DataLoader(TensorDataset(x, y), batch_size=4, shuffle=False)
        model = nn.Linear(2, 1)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.03)
        pos_weight = torch.tensor([2.5])
        exp = (
            TorchExperiment("spec-bce-with-logits-rebuild-test")
            .artifacts("artifacts")
            .torch(
                model=model,
                optimizer=optimizer,
                dataloader=dataloader,
                loss_fn=nn.BCEWithLogitsLoss(pos_weight=pos_weight),
            )
            .goal(primary_metric="loss", direction="min", target=0.02, max_steps=1)
        )
        spec = exp.export_execution_spec()

        self.assertEqual(spec.loss.loss_type, "BCEWithLogitsLoss")
        self.assertEqual(spec.loss.init_kwargs["pos_weight"]["__type__"], "tensor")
        components = build_components_from_spec(spec)
        self.assertIsInstance(components.loss_fn, nn.BCEWithLogitsLoss)
        self.assertTrue(torch.allclose(components.loss_fn.pos_weight, pos_weight))
        result = run_spec(spec)
        self.assertIn(result.state.status, {"goal_reached", "max_steps_reached"})

    def test_torch_execution_spec_rebuilds_adamw_optimizer(self) -> None:
        torch.manual_seed(80)
        x = torch.linspace(-1.0, 1.0, 10).unsqueeze(1)
        y = (0.6 * x) + 0.2
        dataloader = DataLoader(TensorDataset(x, y), batch_size=5, shuffle=False)
        model = nn.Linear(1, 1)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.005, weight_decay=0.02)
        exp = (
            TorchExperiment("spec-adamw-rebuild-test")
            .artifacts("artifacts")
            .torch(
                model=model,
                optimizer=optimizer,
                dataloader=dataloader,
                loss_fn=nn.MSELoss(),
            )
            .goal(primary_metric="loss", direction="min", target=0.02, max_steps=3)
        )
        spec = exp.export_execution_spec()
        self.assertEqual(spec.optimizer.optimizer_type, "AdamW")
        self.assertEqual(spec.optimizer.init_kwargs["weight_decay"], 0.02)
        components = build_components_from_spec(spec)
        self.assertIsInstance(components.optimizer, torch.optim.AdamW)
        self.assertEqual(components.optimizer.param_groups[0]["lr"], 0.005)
        self.assertEqual(components.optimizer.param_groups[0]["weight_decay"], 0.02)

    def test_torch_execution_spec_restores_adamw_optimizer_state(self) -> None:
        torch.manual_seed(81)
        x = torch.linspace(-1.0, 1.0, 10).unsqueeze(1)
        y = (0.6 * x) + 0.2
        dataloader = DataLoader(TensorDataset(x, y), batch_size=5, shuffle=False)
        model = nn.Linear(1, 1)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.005, weight_decay=0.02)
        predictions = model(x)
        loss = nn.MSELoss()(predictions, y)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        exp = (
            TorchExperiment("spec-adamw-state-rebuild-test")
            .artifacts("artifacts")
            .torch(
                model=model,
                optimizer=optimizer,
                dataloader=dataloader,
                loss_fn=nn.MSELoss(),
            )
            .goal(primary_metric="loss", direction="min", target=0.02, max_steps=3)
        )
        spec = exp.export_execution_spec()
        self.assertEqual(spec.optimizer.state_dict["__type__"], "dict")
        components = build_components_from_spec(spec)
        rebuilt_state = components.optimizer.state_dict()
        self.assertGreater(len(rebuilt_state["state"]), 0)
        first_state = next(iter(rebuilt_state["state"].values()))
        self.assertIn("exp_avg", first_state)
        self.assertGreater(float(first_state["step"].item()), 0.0)

    def test_torch_execution_spec_variant_lr_overrides_loaded_optimizer_state(self) -> None:
        torch.manual_seed(82)
        x = torch.linspace(-1.0, 1.0, 10).unsqueeze(1)
        y = (0.6 * x) + 0.2
        dataloader = DataLoader(TensorDataset(x, y), batch_size=5, shuffle=False)
        model = nn.Linear(1, 1)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.005, weight_decay=0.02)
        nn.MSELoss()(model(x), y).backward()
        optimizer.step()
        exp = (
            TorchExperiment("spec-state-variant-lr-test")
            .artifacts("artifacts")
            .torch(
                model=model,
                optimizer=optimizer,
                dataloader=dataloader,
                loss_fn=nn.MSELoss(),
            )
            .goal(primary_metric="loss", direction="min", target=0.02, max_steps=1)
        )
        spec = exp.export_execution_spec()
        spec.optimizer.init_kwargs["lr"] = 0.02
        components = build_components_from_spec(spec)
        self.assertEqual(components.optimizer.param_groups[0]["lr"], 0.02)
        self.assertGreater(len(components.optimizer.state_dict()["state"]), 0)

    def test_torch_execution_spec_rebuilds_step_lr_scheduler(self) -> None:
        torch.manual_seed(80)
        x = torch.linspace(-1.0, 1.0, 10).unsqueeze(1)
        y = (0.6 * x) + 0.2
        dataloader = DataLoader(TensorDataset(x, y), batch_size=5, shuffle=False)
        model = nn.Linear(1, 1)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.04)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.25)
        exp = (
            TorchExperiment("spec-scheduler-rebuild-test")
            .artifacts("artifacts")
            .torch(
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                dataloader=dataloader,
                loss_fn=nn.MSELoss(),
            )
            .goal(primary_metric="loss", direction="min", target=0.02, max_steps=2)
        )
        spec = exp.export_execution_spec()
        self.assertIsInstance(spec.scheduler, TorchSchedulerSpec)
        self.assertEqual(spec.scheduler.scheduler_type, "StepLR")
        self.assertEqual(spec.scheduler.init_kwargs["gamma"], 0.25)
        components = build_components_from_spec(spec)
        rebuilt_scheduler = build_scheduler_from_spec(spec, components.optimizer)
        self.assertIsNotNone(components.scheduler)
        self.assertIsNotNone(rebuilt_scheduler)
        result = run_spec(spec)
        self.assertIn(result.state.status, {"goal_reached", "max_steps_reached"})
        self.assertEqual(result.state.query("scheduler_name"), "StepLR")

    def test_torch_execution_spec_rebuilds_reduce_on_plateau_with_strict_json(self) -> None:
        model = nn.Linear(1, 1)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.04)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=0.25,
            patience=2,
            threshold=0.01,
            threshold_mode="abs",
            cooldown=1,
            min_lr=0.002,
            eps=1e-7,
        )
        exp = (
            TorchExperiment("spec-plateau-scheduler-test")
            .artifacts("artifacts")
            .torch(
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                dataloader=DataLoader(
                    TensorDataset(torch.ones(2, 1), torch.zeros(2, 1)),
                    batch_size=2,
                ),
                loss_fn=nn.MSELoss(),
            )
            .goal(primary_metric="loss", direction="min", max_steps=1)
        )
        spec_path = Path("artifacts/spec-plateau-scheduler-test/execution_spec.json")
        exp.export_execution_spec().to_json(spec_path)
        payload = json.loads(spec_path.read_text(encoding="utf-8"))
        json.dumps(payload, allow_nan=False)

        components = build_components_from_spec(TorchExecutionSpec.from_json(spec_path))
        self.assertIsInstance(components.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau)
        self.assertEqual(components.scheduler.mode, "max")
        self.assertEqual(components.scheduler.factor, 0.25)
        self.assertEqual(components.scheduler.patience, 2)
        self.assertEqual(components.scheduler.threshold, 0.01)
        self.assertEqual(components.scheduler.min_lrs, [0.002])
        self.assertEqual(components.scheduler.best, float("-inf"))

    def test_torch_execution_spec_restores_scheduler_state_from_json(self) -> None:
        torch.manual_seed(83)
        x = torch.linspace(-1.0, 1.0, 10).unsqueeze(1)
        y = (0.6 * x) + 0.2
        dataloader = DataLoader(TensorDataset(x, y), batch_size=5, shuffle=False)
        model = nn.Linear(1, 1)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.04)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.5)
        optimizer.step()
        scheduler.step()
        optimizer.step()
        scheduler.step()
        exp = (
            TorchExperiment("spec-scheduler-state-json-test")
            .artifacts("artifacts")
            .torch(
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                dataloader=dataloader,
                loss_fn=nn.MSELoss(),
            )
            .goal(primary_metric="loss", direction="min", target=0.02, max_steps=2)
        )
        spec_path = Path("artifacts/spec-scheduler-state-json-test/execution_spec.json")
        exp.export_execution_spec().to_json(spec_path)
        spec = TorchExecutionSpec.from_json(spec_path)
        components = build_components_from_spec(spec)
        self.assertIsNotNone(components.scheduler)
        self.assertEqual(components.scheduler.state_dict()["last_epoch"], 2)
        self.assertEqual(components.scheduler.get_last_lr()[0], scheduler.get_last_lr()[0])

    def test_torch_execution_spec_rebuilds_cosine_scheduler(self) -> None:
        torch.manual_seed(84)
        x = torch.linspace(-1.0, 1.0, 10).unsqueeze(1)
        y = (0.6 * x) + 0.2
        dataloader = DataLoader(TensorDataset(x, y), batch_size=5, shuffle=False)
        model = nn.Linear(1, 1)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.04)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=3, eta_min=0.005)
        exp = (
            TorchExperiment("spec-cosine-scheduler-rebuild-test")
            .artifacts("artifacts")
            .torch(
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                dataloader=dataloader,
                loss_fn=nn.MSELoss(),
            )
            .goal(primary_metric="loss", direction="min", target=0.02, max_steps=2)
        )
        spec = exp.export_execution_spec()
        self.assertIsInstance(spec.scheduler, TorchSchedulerSpec)
        self.assertEqual(spec.scheduler.scheduler_type, "CosineAnnealingLR")
        self.assertEqual(spec.scheduler.init_kwargs["T_max"], 3)
        self.assertEqual(spec.scheduler.init_kwargs["eta_min"], 0.005)
        components = build_components_from_spec(spec)
        rebuilt_scheduler = build_scheduler_from_spec(spec, components.optimizer)
        self.assertIsInstance(rebuilt_scheduler, torch.optim.lr_scheduler.CosineAnnealingLR)
        result = run_spec(spec)
        self.assertIn(result.state.status, {"goal_reached", "max_steps_reached"})
        self.assertEqual(result.state.query("scheduler_name"), "CosineAnnealingLR")

    def test_torch_execution_spec_searches_learning_rate_variants(self) -> None:
        torch.manual_seed(80)
        x = torch.linspace(-1.0, 1.0, 16).unsqueeze(1)
        y = (0.8 * x) + 0.2
        dataloader = DataLoader(TensorDataset(x, y), batch_size=4, shuffle=False)
        model = nn.Linear(1, 1)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        exp = (
            TorchExperiment("spec-search-test")
            .artifacts("artifacts")
            .torch(
                model=model,
                optimizer=optimizer,
                dataloader=dataloader,
                loss_fn=nn.MSELoss(),
            )
            .goal(primary_metric="loss", direction="min", target=0.02, max_steps=4)
        )
        search = run_spec_search(
            exp.export_execution_spec(),
            SearchSpace(optimizer_lrs=[0.001, 0.08]),
            metric="loss",
            direction="min",
        )
        self.assertIsInstance(search, SearchResult)
        self.assertEqual(len(search.runs), 2)
        self.assertIsNotNone(search.best)
        self.assertEqual(search.best.variant["optimizer.lr"], 0.08)
        self.assertTrue(search.best.result.state.status in {"goal_reached", "max_steps_reached"})

    def test_cli_runs_and_searches_execution_spec(self) -> None:
        artifacts = Path("artifacts/cli-spec-test")
        if artifacts.exists():
            shutil.rmtree(artifacts)
        torch.manual_seed(80)
        x = torch.linspace(-1.0, 1.0, 16).unsqueeze(1)
        y = (0.8 * x) + 0.1
        dataloader = DataLoader(TensorDataset(x, y), batch_size=4, shuffle=False)
        model = nn.Linear(1, 1)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.04)
        exp = (
            TorchExperiment("cli-spec-test")
            .artifacts(artifacts)
            .torch(
                model=model,
                optimizer=optimizer,
                dataloader=dataloader,
                loss_fn=nn.MSELoss(),
            )
            .goal(primary_metric="loss", direction="min", target=0.05, max_steps=4)
        )
        spec_path = artifacts / "cli-spec-test.json"
        exp.export_execution_spec().to_json(spec_path)

        output = StringIO()
        with redirect_stdout(output):
            exit_code = wetrain_cli(["spec", "run", str(spec_path), "--json"])
        self.assertEqual(exit_code, 0)
        run_payload = json.loads(output.getvalue())
        self.assertIn(run_payload["status"], {"goal_reached", "max_steps_reached"})
        self.assertEqual(run_payload["primary_metric"], "loss")

        output = StringIO()
        with redirect_stdout(output):
            exit_code = wetrain_cli(
                ["spec", "search", str(spec_path), "--lrs", "0.001,0.08", "--metric", "loss", "--json"]
            )
        self.assertEqual(exit_code, 0)
        search_payload = json.loads(output.getvalue())
        self.assertEqual(len(search_payload["runs"]), 2)
        self.assertIsNotNone(search_payload["best"])

    def test_torch_execution_spec_searches_cosine_eta_min_variants(self) -> None:
        torch.manual_seed(85)
        x = torch.linspace(-1.0, 1.0, 16).unsqueeze(1)
        y = (0.8 * x) + 0.2
        dataloader = DataLoader(TensorDataset(x, y), batch_size=4, shuffle=False)
        model = nn.Linear(1, 1)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.04)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=3, eta_min=0.001)
        exp = (
            TorchExperiment("spec-cosine-search-test")
            .artifacts("artifacts")
            .torch(
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                dataloader=dataloader,
                loss_fn=nn.MSELoss(),
            )
            .goal(primary_metric="loss", direction="min", target=0.02, max_steps=3)
        )
        search = run_spec_search(
            exp.export_execution_spec(),
            SearchSpace(scheduler_eta_mins=[0.001, 0.01]),
            metric="loss",
            direction="min",
        )
        self.assertEqual(len(search.runs), 2)
        self.assertEqual(search.runs[0].variant["scheduler.eta_min"], 0.001)
        self.assertEqual(search.runs[1].variant["scheduler.eta_min"], 0.01)
        self.assertEqual(search.runs[0].result.state.query("scheduler_name"), "CosineAnnealingLR")

    def test_torch_execution_spec_adaptive_search_proposes_from_best_run(self) -> None:
        torch.manual_seed(81)
        x = torch.linspace(-1.0, 1.0, 16).unsqueeze(1)
        y = (0.8 * x) + 0.2
        dataloader = DataLoader(TensorDataset(x, y), batch_size=4, shuffle=False)
        model = nn.Linear(1, 1)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        exp = (
            TorchExperiment("adaptive-spec-search-test")
            .artifacts("artifacts")
            .torch(
                model=model,
                optimizer=optimizer,
                dataloader=dataloader,
                loss_fn=nn.MSELoss(),
            )
            .goal(primary_metric="loss", direction="min", target=0.02, max_steps=4)
        )
        search = run_adaptive_spec_search(
            exp.export_execution_spec(),
            SearchSpace(optimizer_lrs=[0.001, 0.08]),
            metric="loss",
            direction="min",
            config=AdaptiveSearchConfig(rounds=2, lr_factors=[1.25], gamma_offsets=[]),
        )
        self.assertEqual(len(search.runs), 3)
        adaptive_run = search.runs[-1]
        self.assertEqual(adaptive_run.round_index, 1)
        self.assertEqual(adaptive_run.proposal_agent, "adaptive-lr-search-agent")
        self.assertAlmostEqual(adaptive_run.variant["optimizer.lr"], 0.1)
        self.assertIsNotNone(search.best)

        graph = search.memory_graph("adaptive-spec-search-test")
        self.assertIn("search:adaptive-spec-search-test", graph.node_ids("search"))
        self.assertEqual(len(graph.find_edges(relation="has_run")), 3)
        self.assertEqual(len(graph.find_edges(relation="best_run")), 1)
        self.assertGreaterEqual(len(graph.find_nodes("search_variant")), 3)

    def test_adaptive_search_reviews_scheduler_proposals_with_supervisor(self) -> None:
        torch.manual_seed(83)
        x = torch.linspace(-1.0, 1.0, 16).unsqueeze(1)
        y = (0.8 * x) + 0.2
        dataloader = DataLoader(TensorDataset(x, y), batch_size=4, shuffle=False)
        model = nn.Linear(1, 1)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.04)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.5)
        exp = (
            TorchExperiment("adaptive-search-supervisor-test")
            .artifacts("artifacts")
            .torch(
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                dataloader=dataloader,
                loss_fn=nn.MSELoss(),
            )
            .goal(primary_metric="loss", direction="min", target=0.02, max_steps=3)
        )
        search = run_adaptive_spec_search(
            exp.export_execution_spec(),
            SearchSpace(optimizer_lrs=[0.04]),
            metric="loss",
            direction="min",
            config=AdaptiveSearchConfig(rounds=2, lr_factors=[], gamma_offsets=[0.1]),
            supervisor=HumanSupervisor(auto_approve={"adjust_learning_rate"}),
        )
        self.assertEqual(len(search.runs), 1)
        self.assertEqual(len(search.proposals), 1)
        proposal = search.proposals[0]
        self.assertEqual(proposal.agent, "scheduler-search-agent")
        self.assertEqual(proposal.action, "run_search_variant")
        self.assertEqual(proposal.risk, "high")
        self.assertTrue(proposal.approval_required)
        self.assertFalse(proposal.approved)
        self.assertEqual(proposal.to_agent_proposal().metadata["variant"]["scheduler.gamma"], 0.6)

        graph = search.memory_graph("adaptive-search-supervisor-test")
        self.assertEqual(len(graph.find_nodes("search_proposal")), 1)
        self.assertEqual(len(graph.find_edges(relation="proposed_run")), 1)

    def test_torch_execution_spec_rebuilds_classification_mlp(self) -> None:
        torch.manual_seed(82)
        x = torch.randn(12, 1, 2, 2)
        y = torch.tensor([0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2], dtype=torch.long)
        dataloader = DataLoader(TensorDataset(x, y), batch_size=4, shuffle=False)
        model = nn.Sequential(
            nn.Flatten(),
            nn.Linear(4, 6),
            nn.ReLU(),
            nn.Dropout(p=0.0),
            nn.Linear(6, 3),
        )
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        class_weights = torch.tensor([1.0, 1.5, 2.0])
        exp = (
            TorchExperiment("spec-classification-mlp-test")
            .artifacts("artifacts")
            .torch(
                model=model,
                optimizer=optimizer,
                dataloader=dataloader,
                loss_fn=nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.1),
            )
            .goal(primary_metric="loss", direction="min", target=0.01, max_steps=2)
        )
        spec = exp.export_execution_spec()
        self.assertEqual([child.module_type for child in spec.model.children], ["Flatten", "Linear", "ReLU", "Dropout", "Linear"])
        self.assertEqual(spec.loss.loss_type, "CrossEntropyLoss")
        self.assertEqual(spec.loss.init_kwargs["label_smoothing"], 0.1)
        self.assertEqual(spec.loss.init_kwargs["weight"]["__type__"], "tensor")
        components = build_components_from_spec(spec)
        self.assertIsInstance(components.model, nn.Sequential)
        self.assertIsInstance(components.model[0], nn.Flatten)
        self.assertIsInstance(components.model[3], nn.Dropout)
        self.assertIsInstance(components.loss_fn, nn.CrossEntropyLoss)
        self.assertTrue(torch.allclose(components.loss_fn.weight, class_weights))
        result = run_spec(spec)
        self.assertIn(result.state.status, {"goal_reached", "max_steps_reached"})
        self.assertIsNotNone(result.state.metric("loss"))

    def test_torch_execution_spec_rebuilds_embedding_layernorm_classifier(self) -> None:
        torch.manual_seed(86)
        x = torch.tensor(
            [
                [0, 1, 2],
                [1, 2, 3],
                [2, 3, 4],
                [3, 4, 5],
                [4, 5, 6],
                [5, 6, 7],
            ],
            dtype=torch.long,
        )
        y = torch.tensor([0, 1, 0, 1, 0, 1], dtype=torch.long)
        dataloader = DataLoader(TensorDataset(x, y), batch_size=3, shuffle=False)
        model = nn.Sequential(
            nn.Embedding(8, 4),
            nn.Flatten(),
            nn.LayerNorm(12),
            nn.Linear(12, 2),
        )
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
        exp = (
            TorchExperiment("spec-embedding-layernorm-test")
            .artifacts("artifacts")
            .torch(
                model=model,
                optimizer=optimizer,
                dataloader=dataloader,
                loss_fn=nn.CrossEntropyLoss(),
            )
            .goal(primary_metric="loss", direction="min", target=0.01, max_steps=2)
        )
        spec = exp.export_execution_spec()
        self.assertEqual(spec.model.children[0].module_type, "Embedding")
        self.assertEqual(spec.model.children[2].module_type, "LayerNorm")
        components = build_components_from_spec(spec)
        self.assertIsInstance(components.model[0], nn.Embedding)
        self.assertIsInstance(components.model[2], nn.LayerNorm)
        result = run_spec(spec)
        self.assertIn(result.state.status, {"goal_reached", "max_steps_reached"})
        self.assertIsNotNone(result.state.metric("loss"))

    def test_torch_execution_spec_rebuilds_small_cnn(self) -> None:
        torch.manual_seed(84)
        x = torch.randn(16, 1, 4, 4)
        y = torch.tensor([0, 1] * 8, dtype=torch.long)
        dataloader = DataLoader(TensorDataset(x, y), batch_size=4, shuffle=False)
        model = nn.Sequential(
            nn.Conv2d(1, 2, kernel_size=3, padding=1),
            nn.BatchNorm2d(2),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            nn.Flatten(),
            nn.Linear(8, 2),
        )
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=0.001)
        exp = (
            TorchExperiment("spec-small-cnn-test")
            .artifacts("artifacts")
            .torch(
                model=model,
                optimizer=optimizer,
                dataloader=dataloader,
                loss_fn=nn.CrossEntropyLoss(),
            )
            .goal(primary_metric="loss", direction="min", target=0.01, max_steps=2)
        )
        spec = exp.export_execution_spec()
        self.assertEqual(
            [child.module_type for child in spec.model.children],
            ["Conv2d", "BatchNorm2d", "ReLU", "MaxPool2d", "Flatten", "Linear"],
        )
        components = build_components_from_spec(spec)
        self.assertIsInstance(components.model[0], nn.Conv2d)
        self.assertIsInstance(components.model[1], nn.BatchNorm2d)
        self.assertIsInstance(components.model[3], nn.MaxPool2d)
        result = run_spec(spec)
        self.assertIn(result.state.status, {"goal_reached", "max_steps_reached"})
        self.assertIsNotNone(result.state.metric("loss"))

    def test_torch_execution_spec_rebuilds_avgpool_cnn(self) -> None:
        torch.manual_seed(87)
        x = torch.randn(8, 1, 4, 4)
        y = torch.tensor([0, 1, 0, 1, 0, 1, 0, 1], dtype=torch.long)
        dataloader = DataLoader(TensorDataset(x, y), batch_size=4, shuffle=False)
        model = nn.Sequential(
            nn.Conv2d(1, 2, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AvgPool2d(kernel_size=2),
            nn.Flatten(),
            nn.Linear(8, 2),
        )
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        exp = (
            TorchExperiment("spec-avgpool-cnn-test")
            .artifacts("artifacts")
            .torch(
                model=model,
                optimizer=optimizer,
                dataloader=dataloader,
                loss_fn=nn.CrossEntropyLoss(),
            )
            .goal(primary_metric="loss", direction="min", target=0.01, max_steps=2)
        )
        spec = exp.export_execution_spec()
        self.assertEqual(spec.model.children[2].module_type, "AvgPool2d")
        components = build_components_from_spec(spec)
        self.assertIsInstance(components.model[2], nn.AvgPool2d)
        result = run_spec(spec)
        self.assertIn(result.state.status, {"goal_reached", "max_steps_reached"})
        self.assertIsNotNone(result.state.metric("loss"))

    def test_torch_execution_spec_exports_sequential_model_tree_and_weights(self) -> None:
        torch.manual_seed(81)
        x = torch.linspace(-1.0, 1.0, 10).unsqueeze(1)
        y = (0.6 * x) + 0.2
        dataloader = DataLoader(TensorDataset(x, y), batch_size=5, shuffle=False)
        model = nn.Sequential(nn.Linear(1, 4), nn.ReLU(), nn.Linear(4, 1))
        with torch.no_grad():
            model[0].weight.fill_(1.25)
            model[0].bias.fill_(0.5)
            model[2].weight.fill_(0.75)
            model[2].bias.fill_(0.1)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.03)
        exp = (
            TorchExperiment("spec-sequential-export-test")
            .artifacts("artifacts")
            .torch(
                model=model,
                optimizer=optimizer,
                dataloader=dataloader,
                loss_fn=nn.MSELoss(),
            )
            .goal(primary_metric="loss", direction="min", target=0.02, max_steps=3)
        )
        spec = exp.export_execution_spec()
        self.assertEqual(spec.model.module_type, "Sequential")
        self.assertEqual([child.module_type for child in spec.model.children], ["Linear", "ReLU", "Linear"])
        rebuilt = build_components_from_spec(spec).model
        self.assertIsInstance(rebuilt, nn.Sequential)
        self.assertTrue(torch.allclose(rebuilt[0].weight, model[0].weight))
        self.assertTrue(torch.allclose(rebuilt[0].bias, model[0].bias))
        self.assertTrue(torch.allclose(rebuilt[2].weight, model[2].weight))
        self.assertTrue(torch.allclose(rebuilt[2].bias, model[2].bias))

    def test_torch_execution_spec_runs_via_runner(self) -> None:
        torch.manual_seed(83)
        x = torch.linspace(-1.0, 1.0, 24).unsqueeze(1)
        y = (0.9 * x) - 0.1
        dataloader = DataLoader(TensorDataset(x, y), batch_size=6, shuffle=False)
        model = nn.Linear(1, 1)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
        exp = (
            TorchExperiment("spec-runner-test")
            .artifacts("artifacts")
            .torch(
                model=model,
                optimizer=optimizer,
                dataloader=dataloader,
                loss_fn=nn.MSELoss(),
            )
            .goal(primary_metric="loss", direction="min", target=0.05, max_steps=12)
        )
        result = run_spec(exp.export_execution_spec())
        self.assertIn(result.state.status, {"goal_reached", "max_steps_reached"})
        self.assertLess(result.state.metric("loss"), 0.2)

    def test_torch_execution_spec_round_trips_into_experiment(self) -> None:
        torch.manual_seed(89)
        x = torch.linspace(-1.0, 1.0, 12).unsqueeze(1)
        y = (0.3 * x) + 0.15
        dataloader = DataLoader(TensorDataset(x, y), batch_size=4, shuffle=False)
        model = nn.Linear(1, 1)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.02)
        exp = (
            TorchExperiment("spec-experiment-test")
            .artifacts("artifacts")
            .torch(
                model=model,
                optimizer=optimizer,
                dataloader=dataloader,
                loss_fn=nn.MSELoss(),
            )
            .goal(primary_metric="loss", direction="min", target=0.05, max_steps=4)
        )
        rebuilt = experiment_from_spec(exp.export_execution_spec(), rank_suffix="rebuilt")
        self.assertEqual(rebuilt.name, "spec-experiment-test-rebuilt")
        self.assertEqual(rebuilt.goal_config.max_steps, 4)
        self.assertEqual(rebuilt.graph.get("torch_dataset").config["batch_size"], 4)

    def test_torch_execution_spec_runs_sequential_model_via_runner(self) -> None:
        torch.manual_seed(91)
        x = torch.linspace(-1.0, 1.0, 32).unsqueeze(1)
        y = (1.4 * x) + 0.2
        dataloader = DataLoader(TensorDataset(x, y), batch_size=8, shuffle=False)
        model = nn.Sequential(nn.Linear(1, 4), nn.ReLU(), nn.Linear(4, 1))
        optimizer = torch.optim.SGD(model.parameters(), lr=0.04)
        exp = (
            TorchExperiment("spec-sequential-runner-test")
            .artifacts("artifacts")
            .torch(
                model=model,
                optimizer=optimizer,
                dataloader=dataloader,
                loss_fn=nn.MSELoss(),
            )
            .goal(primary_metric="loss", direction="min", target=0.1, max_steps=12)
        )
        result = run_spec(exp.export_execution_spec())
        self.assertIn(result.state.status, {"goal_reached", "max_steps_reached"})
        self.assertLess(result.state.metric("loss"), 1.0)

    def test_torch_execution_spec_round_trips_nested_model_tree_from_json(self) -> None:
        torch.manual_seed(94)
        x = torch.linspace(-1.0, 1.0, 32).unsqueeze(1)
        y = (1.2 * x) - 0.1
        dataloader = DataLoader(TensorDataset(x, y), batch_size=8, shuffle=False)
        model = nn.Sequential(nn.Linear(1, 4), nn.GELU(), nn.Linear(4, 1))
        optimizer = torch.optim.Adam(model.parameters(), lr=0.02)
        exp = (
            TorchExperiment("spec-json-roundtrip-test")
            .artifacts("artifacts")
            .torch(
                model=model,
                optimizer=optimizer,
                dataloader=dataloader,
                loss_fn=nn.MSELoss(),
            )
            .goal(primary_metric="loss", direction="min", target=0.1, max_steps=6)
        )
        payload = json.loads(json.dumps(exp.export_execution_spec().to_dict()))
        spec_path = Path("artifacts/spec-json-roundtrip-test/execution_spec.json")
        TorchExecutionSpec.from_dict(payload).to_json(spec_path)
        spec = TorchExecutionSpec.from_json(spec_path)
        self.assertEqual([child.module_type for child in spec.model.children], ["Linear", "GELU", "Linear"])
        components = build_components_from_spec(spec)
        self.assertIsInstance(components.model, nn.Sequential)
        self.assertIsInstance(components.model[1], nn.GELU)
        result = run_spec(spec)
        self.assertIn(result.state.status, {"goal_reached", "max_steps_reached"})
        self.assertIsNotNone(result.state.metric("loss"))

    def test_torch_execution_spec_runs_tanh_sequential_model_via_runner(self) -> None:
        torch.manual_seed(93)
        x = torch.linspace(-1.0, 1.0, 32).unsqueeze(1)
        y = (1.1 * x) + 0.15 + (torch.sign(x) * 0.05)
        dataloader = DataLoader(TensorDataset(x, y), batch_size=8, shuffle=False)
        model = nn.Sequential(nn.Linear(1, 4), nn.Tanh(), nn.Linear(4, 1))
        optimizer = torch.optim.SGD(model.parameters(), lr=0.04)
        exp = (
            TorchExperiment("spec-tanh-runner-test")
            .artifacts("artifacts")
            .torch(
                model=model,
                optimizer=optimizer,
                dataloader=dataloader,
                loss_fn=nn.MSELoss(),
            )
            .goal(primary_metric="loss", direction="min", target=0.1, max_steps=12)
        )
        spec = exp.export_execution_spec()
        self.assertEqual([child.module_type for child in spec.model.children], ["Linear", "Tanh", "Linear"])
        result = run_spec(spec)
        self.assertIn(result.state.status, {"goal_reached", "max_steps_reached"})
        self.assertLess(result.state.metric("loss"), 1.0)
