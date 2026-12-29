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
    InterventionRule,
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


class TestTorchRuntimeFlow(unittest.TestCase):
    def test_torch_experiment_runs_with_real_model(self) -> None:
        torch.manual_seed(3)
        x = torch.linspace(-2.0, 2.0, 64).unsqueeze(1)
        noise = torch.randn_like(x) * 0.03
        y = (2.5 * x) - 0.75 + noise
        dataloader = DataLoader(TensorDataset(x, y), batch_size=16, shuffle=True)
        model = nn.Linear(1, 1)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.08)

        result = (
            TorchExperiment("torch-test")
            .artifacts("artifacts")
            .torch(
                model=model,
                optimizer=optimizer,
                dataloader=dataloader,
                loss_fn=nn.MSELoss(),
            )
            .goal(primary_metric="loss", direction="min", target=0.03, max_steps=80)
            .agent(AdaptiveLRAgent(patience=4, reduce_factor=0.5, min_delta=1e-4))
            .agent(MemoryAgent())
            .agent(ReportAgent())
            .run()
        )
        self.assertIn(result.state.status, {"goal_reached", "max_steps_reached"})
        self.assertIsNotNone(result.state.metric("gradient_norm"))
        self.assertLess(result.state.metric("loss"), 0.05)
        self.assertIsNotNone(result.report)
        self.assertIsNotNone(result.state.query("activation_abs_mean"))
        self.assertIsNotNone(result.state.query("optimizer_param_groups"))
        self.assertIsNotNone(result.state.query("step_latency_ms"))
        self.assertIsNotNone(result.state.query("throughput_samples_per_sec"))
        self.assertIsNotNone(result.state.query("model_dtype"))

    def test_torch_experiment_includes_agent_plan(self) -> None:
        torch.manual_seed(7)
        x = torch.linspace(-1.0, 1.0, 16).unsqueeze(1)
        y = (0.4 * x) + 0.1
        dataloader = DataLoader(TensorDataset(x, y), batch_size=4, shuffle=False)
        model = nn.Linear(1, 1)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

        result = (
            TorchExperiment("torch-agent-plan-test")
            .artifacts("artifacts")
            .torch(
                model=model,
                optimizer=optimizer,
                dataloader=dataloader,
                loss_fn=nn.MSELoss(),
            )
            .goal(primary_metric="loss", direction="min", target=0.01, max_steps=2)
            .agent(MemoryAgent())
            .run()
        )
        self.assertEqual(result.agent_plan["plans"][0]["agent"], "memory-agent")
        self.assertEqual(result.graph.get("agent_plan").config["plans"][0]["actions"], ["persist_memory"])

    def test_torch_runtime_supports_freeze_and_unfreeze_mutation(self) -> None:
        torch.manual_seed(11)
        x = torch.linspace(-1.0, 1.0, 64).unsqueeze(1)
        y = (1.5 * x) + 0.5
        dataloader = DataLoader(TensorDataset(x, y), batch_size=16, shuffle=False)
        model = nn.Sequential(nn.Linear(1, 4), nn.ReLU(), nn.Linear(4, 1))
        optimizer = torch.optim.SGD(model.parameters(), lr=0.05)

        result = (
            TorchExperiment("torch-mutation-test")
            .artifacts("artifacts")
            .torch(
                model=model,
                optimizer=optimizer,
                dataloader=dataloader,
                loss_fn=nn.MSELoss(),
            )
            .goal(primary_metric="loss", direction="min", target=0.05, max_steps=20)
            .interventions(InterventionPolicy({
                "freeze_modules": InterventionRule(max_calls=1),
                "unfreeze_modules": InterventionRule(max_calls=1),
            }))
            .agent(FreezeModuleAgent(module_names=["0"], loss_threshold=0.1))
            .agent(UnfreezeModuleAgent(module_names=["0"], loss_threshold=0.08))
            .agent(MemoryAgent())
            .run()
        )

        timeline = "\n".join(result.events.timeline())
        self.assertIn("freeze-module-agent executed freeze_modules", timeline)
        self.assertIn("unfreeze-module-agent executed unfreeze_modules", timeline)
        self.assertIn("trainable_parameter_count", result.graph.get("optimizer").config)
        self.assertIsNotNone(result.state.query("unfrozen_parameters"))

    def test_torch_runtime_supports_lora_injection_and_removal(self) -> None:
        torch.manual_seed(17)
        x = torch.linspace(-1.0, 1.0, 48).unsqueeze(1)
        y = (1.2 * x) + 0.3 + (torch.sign(x) * 0.2)
        dataloader = DataLoader(TensorDataset(x, y), batch_size=8, shuffle=False)
        model = nn.Sequential(nn.Linear(1, 4), nn.ReLU(), nn.Linear(4, 1))
        optimizer = torch.optim.SGD(model.parameters(), lr=0.03)

        result = (
            TorchExperiment("torch-lora-test")
            .artifacts("artifacts")
            .torch(
                model=model,
                optimizer=optimizer,
                dataloader=dataloader,
                loss_fn=nn.MSELoss(),
            )
            .goal(primary_metric="loss", direction="min", target=0.05, max_steps=24)
            .interventions(InterventionPolicy({
                "inject_adapters": InterventionRule(max_calls=1),
                "remove_adapters": InterventionRule(max_calls=1),
            }))
            .agent(InjectLoRAAgent(module_names=["2"], loss_threshold=0.15, rank=2, alpha=1.0))
            .agent(RemoveLoRAAgent(module_names=["2"], loss_threshold=0.08))
            .agent(MemoryAgent())
            .run()
        )
        timeline = "\n".join(result.events.timeline())
        self.assertIn("inject-lora-agent executed inject_adapters", timeline)
        self.assertIn("remove-lora-agent executed remove_adapters", timeline)
        self.assertIn("adapter_parameter_count", result.graph.get("optimizer").config)
        self.assertEqual(result.graph.get("torch_model").config["active_adapters"], {})
        self.assertEqual(result.state.query("active_adapters"), {})

    def test_direct_lora_wrapper_is_injected(self) -> None:
        model = nn.Sequential(nn.Linear(1, 4), nn.ReLU(), nn.Linear(4, 1))
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        dataloader = DataLoader(TensorDataset(torch.zeros(4, 1), torch.zeros(4, 1)), batch_size=2)
        exp = TorchExperiment("direct-lora").torch(
            model=model,
            optimizer=optimizer,
            dataloader=dataloader,
            loss_fn=nn.MSELoss(),
        )
        injected = exp.torch_adapter.inject_lora(AdapterSpec(module_names=["2"], rank=2, alpha=1.0))
        self.assertEqual(injected, ["2"])
        self.assertIsInstance(model[2], LoRALinear)

    def test_curriculum_agent_mutates_dataset_difficulty(self) -> None:
        torch.manual_seed(29)
        x = torch.linspace(-1.0, 1.0, 40).unsqueeze(1)
        y = (0.9 * x) + 0.1
        dataloader = DataLoader(TensorDataset(x, y), batch_size=8, shuffle=False)
        model = nn.Linear(1, 1)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

        result = (
            TorchExperiment("curriculum-test")
            .artifacts("artifacts")
            .torch(
                model=model,
                optimizer=optimizer,
                dataloader=dataloader,
                loss_fn=nn.MSELoss(),
            )
            .goal(primary_metric="loss", direction="min", target=0.02, max_steps=12)
            .interventions(InterventionPolicy({
                "set_data_curriculum": InterventionRule(max_calls=1),
            }))
            .agent(CurriculumAgent(trigger_loss=0.05, difficulty_scale=0.5))
            .run()
        )
        timeline = "\n".join(result.events.timeline())
        self.assertIn("curriculum-agent executed set_data_curriculum", timeline)
        self.assertEqual(result.graph.get("torch_dataset").config["difficulty_scale"], 0.5)
        self.assertEqual(result.state.query("difficulty_scale"), 0.5)

    def test_hard_sample_agent_mutates_sample_weighting(self) -> None:
        torch.manual_seed(37)
        x = torch.linspace(-1.0, 1.0, 48).unsqueeze(1)
        y = (1.6 * x) + 0.2
        dataloader = DataLoader(TensorDataset(x, y), batch_size=8, shuffle=False)
        model = nn.Linear(1, 1)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

        result = (
            TorchExperiment("hard-sample-test")
            .artifacts("artifacts")
            .torch(
                model=model,
                optimizer=optimizer,
                dataloader=dataloader,
                loss_fn=nn.MSELoss(),
            )
            .goal(primary_metric="loss", direction="min", target=0.02, max_steps=12)
            .interventions(InterventionPolicy({
                "set_hard_sample_weight": InterventionRule(max_calls=1),
            }))
            .agent(HardSampleMiningAgent(trigger_loss=0.05, hard_sample_weight=2.5))
            .run()
        )
        timeline = "\n".join(result.events.timeline())
        self.assertIn("hard-sample-agent executed set_hard_sample_weight", timeline)
        self.assertEqual(result.graph.get("torch_dataset").config["hard_sample_weight"], 2.5)
        self.assertEqual(result.state.query("hard_sample_weight"), 2.5)

    def test_torch_runtime_exposes_runtime_telemetry(self) -> None:
        torch.manual_seed(41)
        x = torch.linspace(-1.0, 1.0, 32).unsqueeze(1)
        y = (1.0 * x) + 0.1
        dataloader = DataLoader(TensorDataset(x, y), batch_size=8, shuffle=False)
        model = nn.Linear(1, 1)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.02)

        result = (
            TorchExperiment("telemetry-test")
            .artifacts("artifacts")
            .torch(
                model=model,
                optimizer=optimizer,
                dataloader=dataloader,
                loss_fn=nn.MSELoss(),
                use_amp=False,
            )
            .goal(primary_metric="loss", direction="min", target=0.02, max_steps=6)
            .run()
        )
        self.assertGreater(result.state.query("step_latency_ms"), 0.0)
        self.assertGreater(result.state.query("throughput_samples_per_sec"), 0.0)
        self.assertIn("float", result.state.query("model_dtype"))
        self.assertEqual(result.state.query("amp_enabled"), 0.0)

    def test_torch_runtime_accepts_amp_and_compile_flags(self) -> None:
        torch.manual_seed(47)
        x = torch.linspace(-1.0, 1.0, 16).unsqueeze(1)
        y = (0.7 * x) + 0.05
        dataloader = DataLoader(TensorDataset(x, y), batch_size=4, shuffle=False)
        model = nn.Linear(1, 1)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.02)

        result = (
            TorchExperiment("amp-compile-test")
            .artifacts("artifacts")
            .torch(
                model=model,
                optimizer=optimizer,
                dataloader=dataloader,
                loss_fn=nn.MSELoss(),
                use_amp=True,
                use_compile=True,
            )
            .goal(primary_metric="loss", direction="min", target=0.02, max_steps=4)
            .run()
        )
        self.assertEqual(result.graph.get("torch_model").config["amp_enabled"], True)
        self.assertEqual(result.graph.get("torch_model").config["compile_enabled"], True)
        self.assertIn(result.state.query("amp_requested"), {0.0, 1.0})
        self.assertIn(result.state.query("compile_requested"), {0.0, 1.0})
        self.assertIn(result.state.query("amp_enabled"), {0.0, 1.0})
        self.assertIn(result.state.query("compile_enabled"), {0.0, 1.0})

    def test_torch_runtime_supports_step_lr_scheduler(self) -> None:
        torch.manual_seed(53)
        x = torch.linspace(-1.0, 1.0, 16).unsqueeze(1)
        y = (0.4 * x) + 0.1
        dataloader = DataLoader(TensorDataset(x, y), batch_size=4, shuffle=False)
        model = nn.Linear(1, 1)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.08)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.5)

        result = (
            TorchExperiment("scheduler-test")
            .artifacts("artifacts")
            .torch(
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                dataloader=dataloader,
                loss_fn=nn.MSELoss(),
            )
            .goal(primary_metric="loss", direction="min", target=0.02, max_steps=3)
            .run()
        )
        self.assertEqual(result.graph.get("optimizer").config["scheduler"], "StepLR")
        self.assertLess(result.graph.get("optimizer").config["learning_rate"], 0.08)
        self.assertEqual(result.state.query("scheduler_name"), "StepLR")
        self.assertLess(result.state.query("scheduler_last_lr"), 0.08)

    def test_scheduler_gamma_agent_mutates_step_lr(self) -> None:
        torch.manual_seed(55)
        x = torch.linspace(-1.0, 1.0, 16).unsqueeze(1)
        y = (0.4 * x) + 0.1
        dataloader = DataLoader(TensorDataset(x, y), batch_size=4, shuffle=False)
        model = nn.Linear(1, 1)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.08)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.9)

        result = (
            TorchExperiment("scheduler-gamma-agent-test")
            .artifacts("artifacts")
            .torch(
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                dataloader=dataloader,
                loss_fn=nn.MSELoss(),
            )
            .goal(primary_metric="loss", direction="min", target=0.02, max_steps=3)
            .interventions(InterventionPolicy({
                "set_scheduler_gamma": InterventionRule(max_calls=1),
            }))
            .agent(SchedulerGammaAgent(trigger_loss=0.01, gamma=0.25))
            .run()
        )
        timeline = "\n".join(result.events.timeline())
        self.assertIn("scheduler-gamma-agent executed set_scheduler_gamma", timeline)
        self.assertEqual(result.graph.get("optimizer").config["scheduler_gamma"], 0.25)
        self.assertEqual(result.state.query("scheduler_gamma"), 0.25)

    def test_torch_runtime_reports_distributed_request_state(self) -> None:
        torch.manual_seed(59)
        x = torch.linspace(-1.0, 1.0, 16).unsqueeze(1)
        y = (0.5 * x) + 0.1
        dataloader = DataLoader(TensorDataset(x, y), batch_size=4, shuffle=False)
        model = nn.Linear(1, 1)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.02)

        result = (
            TorchExperiment("distributed-request-test")
            .artifacts("artifacts")
            .torch(
                model=model,
                optimizer=optimizer,
                dataloader=dataloader,
                loss_fn=nn.MSELoss(),
                execution=ExecutionConfig(mode="ddp", world_size=2, rank=0),
            )
            .goal(primary_metric="loss", direction="min", target=0.02, max_steps=4)
            .run()
        )
        self.assertEqual(result.state.query("distributed_requested"), 1.0)
        self.assertEqual(result.state.query("distributed_supported"), 0.0)
        warning = str(result.state.query("execution_warning"))
        self.assertTrue(
            "distributed execution requested" in warning or "falling back to single-process" in warning,
            msg=warning,
        )

    def test_torch_runtime_supports_minimal_ddp_world_size_one(self) -> None:
        torch.manual_seed(67)
        x = torch.linspace(-1.0, 1.0, 16).unsqueeze(1)
        y = (0.5 * x) + 0.1
        dataloader = DataLoader(TensorDataset(x, y), batch_size=4, shuffle=False)
        model = nn.Linear(1, 1)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.02)

        result = (
            TorchExperiment("ddp-world-size-one-test")
            .artifacts("artifacts")
            .torch(
                model=model,
                optimizer=optimizer,
                dataloader=dataloader,
                loss_fn=nn.MSELoss(),
                execution=ExecutionConfig(mode="ddp", world_size=1, rank=0),
            )
            .goal(primary_metric="loss", direction="min", target=0.02, max_steps=4)
            .run()
        )
        self.assertEqual(result.state.query("distributed_requested"), 1.0)
        self.assertEqual(result.state.query("distributed_supported"), 1.0)
        self.assertEqual(result.state.query("world_size"), 1.0)
        self.assertEqual(result.state.query("rank"), 0.0)

    def test_torch_runtime_supports_optimizer_switch_mutation(self) -> None:
        torch.manual_seed(71)
        x = torch.linspace(-1.0, 1.0, 32).unsqueeze(1)
        y = (0.9 * x) - 0.2
        dataloader = DataLoader(TensorDataset(x, y), batch_size=8, shuffle=False)
        model = nn.Linear(1, 1)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

        result = (
            TorchExperiment("optimizer-switch-test")
            .artifacts("artifacts")
            .torch(
                model=model,
                optimizer=optimizer,
                dataloader=dataloader,
                loss_fn=nn.MSELoss(),
            )
            .goal(primary_metric="loss", direction="min", target=0.02, max_steps=6)
            .interventions(InterventionPolicy({
                "switch_optimizer": InterventionRule(max_calls=1),
                "adjust_learning_rate": InterventionRule(max_calls=1),
            }))
            .agent(SwitchOptimizerAgent("adamw", trigger_loss=0.05, learning_rate=0.02, weight_decay=0.01))
            .run()
        )
        timeline = "\n".join(result.events.timeline())
        self.assertIn("switch-optimizer-agent executed switch_optimizer", timeline)
        self.assertEqual(result.graph.get("optimizer").config["name"], "adamw")
        self.assertEqual(result.graph.get("optimizer").config["learning_rate"], 0.02)
        self.assertEqual(result.graph.get("optimizer").config["optimizer_kwargs"]["weight_decay"], 0.01)
        self.assertEqual(result.state.query("optimizer_name"), "adamw")

