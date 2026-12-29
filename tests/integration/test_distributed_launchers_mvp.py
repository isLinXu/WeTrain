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
from unittest.mock import patch

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, TensorDataset

from wetrain import (
    AdapterSpec,
    AdaptiveLRAgent,
    AdaptiveSearchConfig,
    AgentDecision,
    AgentPlanBundle,
    AgentProposal,
    ArtifactRegistry,
    AsyncAgentConfig,
    BaseAgent,
    CheckpointManager,
    CompositeAgent,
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
    TorchAgentCodecRegistry,
    TorchAgentSpec,
    TorchDatasetCodecRegistry,
    TorchExecutionSpec,
    TorchExperiment,
    TorchLossCodecRegistry,
    TorchModelCodecRegistry,
    TorchOptimizerCodecRegistry,
    TorchrunLaunchConfig,
    TorchSchedulerCodecRegistry,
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


class RankDivergentLRAgent(BaseAgent):
    """Proposes a rank-dependent learning rate to force divergence without broadcast."""

    name = "rank-divergent-lr-agent"

    def __init__(self) -> None:
        self._done = False

    def decide(self, graph, state):
        if self._done:
            return None
        rank = int(state.query("rank") or 0)
        learning_rate = 0.05 if rank == 0 else 0.5
        return AgentDecision(
            action="adjust_learning_rate",
            reason=f"rank {rank} proposal",
            payload={"learning_rate": learning_rate},
        )

    def apply(self, graph, mutations, decision) -> None:
        mutations.set_learning_rate(decision.payload["learning_rate"])
        self._done = True


class RegisteredCustomLRAgent(BaseAgent):
    """Small custom Agent used to verify explicit spawn codec reconstruction."""

    name = "registered-custom-lr-agent"

    def __init__(self, learning_rate: float) -> None:
        self.learning_rate = float(learning_rate)
        self._set_checkpoint_config({"learning_rate": self.learning_rate})
        self._done = False

    def decide(self, graph, state):
        if self._done:
            return None
        return AgentDecision(
            action="adjust_learning_rate",
            reason="registered custom Agent codec integration test",
            payload={"learning_rate": self.learning_rate},
        )

    def apply(self, graph, mutations, decision) -> None:
        mutations.set_learning_rate(decision.payload["learning_rate"])
        self._done = True


def encode_registered_custom_lr(agent: BaseAgent) -> dict[str, float]:
    assert type(agent) is RegisteredCustomLRAgent
    return {"learning_rate": agent.learning_rate}


def build_registered_custom_lr(config: dict[str, float]) -> BaseAgent:
    return RegisteredCustomLRAgent(**config)


def registered_custom_lr_codecs() -> TorchAgentCodecRegistry:
    return TorchAgentCodecRegistry().register(
        "tests.registered-custom-lr.v1",
        RegisteredCustomLRAgent,
        encode_config=encode_registered_custom_lr,
        build=build_registered_custom_lr,
    )


class RegisteredCustomTorchModel(nn.Module):
    """Small custom architecture used to verify model codec spawn support."""

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.encoder = nn.Linear(1, self.hidden_size)
        self.activation = nn.Tanh()
        self.head = nn.Linear(self.hidden_size, 1)

    def forward(self, inputs):
        return self.head(self.activation(self.encoder(inputs)))


def encode_registered_custom_model(model: nn.Module) -> dict[str, int]:
    assert type(model) is RegisteredCustomTorchModel
    return {"hidden_size": model.hidden_size}


def build_registered_custom_model(config: dict[str, int]) -> nn.Module:
    return RegisteredCustomTorchModel(**config)


def registered_custom_model_codecs() -> TorchModelCodecRegistry:
    return TorchModelCodecRegistry().register(
        "tests.registered-custom-torch-model.v1",
        RegisteredCustomTorchModel,
        encode_config=encode_registered_custom_model,
        build=build_registered_custom_model,
    )


class RegisteredCustomTorchLoss(nn.Module):
    """Stateful, non-trainable loss used to verify worker reconstruction."""

    def __init__(self, scale: float) -> None:
        super().__init__()
        self.scale = float(scale)
        self.register_buffer("scale_buffer", torch.tensor(self.scale))

    def forward(self, predictions, targets):
        return (predictions - targets).square().mean() * self.scale_buffer


def encode_registered_custom_loss(loss_fn: nn.Module) -> dict[str, float]:
    assert type(loss_fn) is RegisteredCustomTorchLoss
    return {"scale": loss_fn.scale}


def build_registered_custom_loss(config: dict[str, float]) -> nn.Module:
    return RegisteredCustomTorchLoss(**config)


def build_wrong_registered_custom_loss(_config: dict[str, float]) -> nn.Module:
    return RegisteredCustomTorchLoss(scale=9.0)


def registered_custom_loss_codecs() -> TorchLossCodecRegistry:
    return TorchLossCodecRegistry().register(
        "tests.registered-custom-torch-loss.v1",
        RegisteredCustomTorchLoss,
        encode_config=encode_registered_custom_loss,
        build=build_registered_custom_loss,
    )


class RegisteredCustomScaledSGD(torch.optim.SGD):
    def __init__(self, params, *, scale: float, **kwargs) -> None:
        self.scale = float(scale)
        super().__init__(params, **kwargs)

    def step(self, closure=None):
        original_lrs = [group["lr"] for group in self.param_groups]
        for group, learning_rate in zip(self.param_groups, original_lrs, strict=True):
            group["lr"] = learning_rate * self.scale
        try:
            return super().step(closure)
        finally:
            for group, learning_rate in zip(self.param_groups, original_lrs, strict=True):
                group["lr"] = learning_rate


def encode_registered_custom_optimizer(optimizer: torch.optim.Optimizer) -> dict[str, float]:
    assert type(optimizer) is RegisteredCustomScaledSGD
    return {"scale": optimizer.scale}


def build_registered_custom_optimizer(parameter_groups, config: dict[str, float]) -> torch.optim.Optimizer:
    groups = [{"params": parameters} for parameters in parameter_groups]
    return RegisteredCustomScaledSGD(groups, lr=0.04, scale=config["scale"])


def registered_custom_optimizer_codecs() -> TorchOptimizerCodecRegistry:
    return TorchOptimizerCodecRegistry().register(
        "tests.registered-custom-scaled-sgd.v1",
        RegisteredCustomScaledSGD,
        encode_config=encode_registered_custom_optimizer,
        build=build_registered_custom_optimizer,
    )


class RegisteredCustomStepLR(torch.optim.lr_scheduler.StepLR):
    """Custom scheduler used to verify execution-spec reconstruction in workers."""

    def __init__(self, optimizer, *, step_size: int, gamma: float, schedule_scale: float) -> None:
        self.schedule_scale = float(schedule_scale)
        super().__init__(optimizer, step_size=step_size, gamma=gamma * self.schedule_scale)


def encode_registered_custom_scheduler(
    scheduler: torch.optim.lr_scheduler.LRScheduler,
) -> dict[str, int | float]:
    assert type(scheduler) is RegisteredCustomStepLR
    return {
        "step_size": scheduler.step_size,
        "gamma": scheduler.gamma / scheduler.schedule_scale,
        "schedule_scale": scheduler.schedule_scale,
    }


def build_registered_custom_scheduler(
    optimizer: torch.optim.Optimizer,
    config: dict[str, int | float],
) -> torch.optim.lr_scheduler.LRScheduler:
    return RegisteredCustomStepLR(optimizer, **config)


def registered_custom_scheduler_codecs() -> TorchSchedulerCodecRegistry:
    return TorchSchedulerCodecRegistry().register(
        "tests.registered-custom-step-lr.v1",
        RegisteredCustomStepLR,
        encode_config=encode_registered_custom_scheduler,
        build=build_registered_custom_scheduler,
    )


class RegisteredCustomRegressionDataset(Dataset):
    """Small generated map-style dataset represented by config, not samples."""

    def __init__(self, count: int, slope: float, intercept: float) -> None:
        self.count = int(count)
        self.slope = float(slope)
        self.intercept = float(intercept)

    def __len__(self) -> int:
        return self.count

    def __getitem__(self, index: int):
        value = torch.tensor([index / max(1, self.count)], dtype=torch.float32)
        return value, (value * self.slope) + self.intercept


def encode_registered_custom_dataset(dataset: Dataset) -> dict[str, int | float]:
    assert type(dataset) is RegisteredCustomRegressionDataset
    return {"count": dataset.count, "slope": dataset.slope, "intercept": dataset.intercept}


def build_registered_custom_dataset(config: dict[str, int | float]) -> Dataset:
    return RegisteredCustomRegressionDataset(**config)


def registered_custom_dataset_codecs() -> TorchDatasetCodecRegistry:
    return TorchDatasetCodecRegistry().register(
        "tests.registered-custom-regression-dataset.v1",
        RegisteredCustomRegressionDataset,
        encode_config=encode_registered_custom_dataset,
        build=build_registered_custom_dataset,
    )


def _decision_broadcast_worker(rank, world_size, init_method, queue):
    try:
        torch.manual_seed(11)
        x = torch.linspace(-1.0, 1.0, 16).unsqueeze(1)
        y = (0.5 * x) + 0.1
        dataloader = DataLoader(TensorDataset(x, y), batch_size=4, shuffle=False)
        model = nn.Linear(1, 1)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.2)
        exp = (
            TorchExperiment(f"decision-broadcast-rank{rank}")
            .torch(
                model=model,
                optimizer=optimizer,
                dataloader=dataloader,
                loss_fn=nn.MSELoss(),
                execution=ExecutionConfig(
                    mode="ddp",
                    world_size=world_size,
                    rank=rank,
                    init_method=init_method,
                ),
            )
            .goal(primary_metric="loss", direction="min", target=0.0, max_steps=3)
            .interventions(InterventionPolicy.learning_rate(max_calls=1))
            .agent(RankDivergentLRAgent())
        )
        result = exp.run()
        queue.put((rank, "ok", float(result.state.optimization.get("learning_rate"))))
    except Exception as exc:  # noqa: BLE001
        queue.put((rank, "error", repr(exc)))


class TestDistributedDecisionBroadcast(unittest.TestCase):
    def test_rank0_decision_is_broadcast_so_all_ranks_apply_identical_mutation(self) -> None:
        from multiprocessing import get_context
        from os import close as os_close
        from tempfile import mkstemp

        world_size = 2
        fd, path = mkstemp(prefix="wetrain-decision-broadcast-", suffix=".init")
        os_close(fd)
        Path(path).unlink(missing_ok=True)
        init_method = f"file://{path}"

        ctx = get_context("spawn")
        queue = ctx.Queue()
        processes = [
            ctx.Process(target=_decision_broadcast_worker, args=(rank, world_size, init_method, queue))
            for rank in range(world_size)
        ]
        for process in processes:
            process.start()

        results = {}
        try:
            for _ in range(world_size):
                rank, status, value = queue.get(timeout=120)
                results[rank] = (status, value)
        finally:
            for process in processes:
                process.join(timeout=10)
                if process.is_alive():
                    process.terminate()
            Path(path).unlink(missing_ok=True)

        self.assertEqual(set(results), {0, 1})
        for rank, (status, value) in results.items():
            self.assertEqual(status, "ok", msg=f"rank {rank} failed: {value}")
        # Rank 1 proposed 0.5 locally, but the broadcast forces rank 0's 0.05 everywhere.
        self.assertAlmostEqual(results[0][1], 0.05, places=6)
        self.assertAlmostEqual(results[1][1], 0.05, places=6)


def _reduce_on_plateau_ddp_worker(rank, world_size, init_method, artifact_root, sync_metrics, queue):
    try:
        torch.manual_seed(23)
        model = nn.Linear(1, 1, bias=False)
        with torch.no_grad():
            model.weight.zero_()
        target = 2.0 if rank else 0.0
        loader = DataLoader(TensorDataset(torch.ones(1, 1), torch.full((1, 1), target)), batch_size=1)
        optimizer = torch.optim.SGD(model.parameters(), lr=1.0)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=0.5,
            patience=0,
        )
        experiment = (
            TorchExperiment(f"plateau-ddp-{rank}")
            .artifacts(Path(artifact_root) / f"rank-{rank}")
            .torch(
                model=model,
                optimizer=optimizer,
                dataloader=loader,
                loss_fn=nn.MSELoss(),
                scheduler=scheduler,
                execution=ExecutionConfig(
                    mode="ddp",
                    world_size=world_size,
                    rank=rank,
                    init_method=init_method,
                    sync_metrics=sync_metrics,
                ),
            )
            .goal(primary_metric="loss", direction="min", max_steps=3)
        )
        result = experiment.run()
        queue.put(
            (
                rank,
                "ok",
                result.state.status,
                float(scheduler.best),
                float(optimizer.param_groups[0]["lr"]),
                int(scheduler.last_epoch),
            )
        )
    except Exception as exc:  # noqa: BLE001
        queue.put((rank, "error", repr(exc)))


@pytest.mark.parametrize("sync_metrics", [True, False])
def test_reduce_on_plateau_scheduler_keeps_all_ddp_ranks_in_sync(tmp_path, sync_metrics):
    from multiprocessing import get_context
    from os import close as os_close
    from tempfile import mkstemp

    world_size = 2
    fd, path = mkstemp(prefix="wetrain-plateau-ddp-", suffix=".init")
    os_close(fd)
    Path(path).unlink(missing_ok=True)
    context = get_context("spawn")
    queue = context.Queue()
    processes = [
        context.Process(
            target=_reduce_on_plateau_ddp_worker,
            args=(rank, world_size, f"file://{path}", str(tmp_path), sync_metrics, queue),
        )
        for rank in range(world_size)
    ]
    for process in processes:
        process.start()

    results = {}
    try:
        for _ in range(world_size):
            item = queue.get(timeout=120)
            results[item[0]] = item[1:]
    finally:
        for process in processes:
            process.join(timeout=10)
            if process.is_alive():
                process.terminate()
        Path(path).unlink(missing_ok=True)

    assert set(results) == {0, 1}
    for rank, item in results.items():
        assert item[0] == "ok", f"rank {rank} failed: {item}"
        assert item[1] == "max_steps_reached"
        assert item[2] == pytest.approx(2.0)
        assert item[3] == pytest.approx(0.25)
        assert item[4] == 3

def _param_sync_worker(rank, world_size, init_method, queue):
    """Train a small model with DDP and return the model's state_dict."""
    try:
        torch.manual_seed(42 + rank)
        x = torch.linspace(-1.0, 1.0, 16).unsqueeze(1)
        y = (0.5 * x) + 0.1
        dataloader = DataLoader(TensorDataset(x, y), batch_size=4, shuffle=False)
        model = nn.Linear(1, 1)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.02)
        exp = (
            TorchExperiment(f"param-sync-rank{rank}")
            .artifacts("artifacts")
            .torch(
                model=model,
                optimizer=optimizer,
                dataloader=dataloader,
                loss_fn=nn.MSELoss(),
                execution=ExecutionConfig(
                    mode="ddp",
                    world_size=world_size,
                    rank=rank,
                    init_method=init_method,
                ),
            )
            .goal(primary_metric="loss", direction="min", target=0.0, max_steps=8)
        )
        result = exp.run()
        # Extract model parameters after distributed training
        state_dict = model.state_dict()
        param_tensors = {k: v.detach().cpu().numpy().copy() for k, v in state_dict.items()}
        queue.put((rank, "ok", param_tensors, float(result.state.metrics.get("loss", 0))))
    except Exception as exc:  # noqa: BLE001
        queue.put((rank, "error", repr(exc), None))


class TestDistributedLauncherFlow(unittest.TestCase):
    def test_ddp_trained_model_parameters_are_identical_across_ranks(self) -> None:
        """After DDP training, all ranks must hold identical model parameters."""
        from multiprocessing import get_context
        from os import close as os_close
        from tempfile import mkstemp

        world_size = 2
        fd, path = mkstemp(prefix="wetrain-param-sync-", suffix=".init")
        os_close(fd)
        Path(path).unlink(missing_ok=True)
        init_method = f"file://{path}"

        ctx = get_context("spawn")
        queue = ctx.Queue()
        processes = [
            ctx.Process(target=_param_sync_worker, args=(rank, world_size, init_method, queue))
            for rank in range(world_size)
        ]
        for process in processes:
            process.start()

        results = {}
        try:
            for _ in range(world_size):
                item = queue.get(timeout=120)
                rank = item[0]
                results[rank] = item
        finally:
            for process in processes:
                process.join(timeout=10)
                if process.is_alive():
                    process.terminate()
            Path(path).unlink(missing_ok=True)

        self.assertEqual(set(results), {0, 1})
        for rank in results:
            status = results[rank][1]
            self.assertEqual(status, "ok", msg=f"rank {rank} failed: {results[rank][2]}")

        # Compare parameter tensors across ranks
        params_0 = results[0][2]
        params_1 = results[1][2]
        self.assertEqual(set(params_0), set(params_1))
        for key in params_0:
            self.assertTrue(
                torch.allclose(torch.as_tensor(params_0[key]), torch.as_tensor(params_1[key])),
                f"Parameter {key} diverged between ranks",
            )


    def test_torch_execution_spec_runs_in_multi_process_ddp_mode(self) -> None:
        torch.manual_seed(97)
        x = torch.linspace(-1.0, 1.0, 16).unsqueeze(1)
        y = (0.5 * x) + 0.1
        dataloader = DataLoader(TensorDataset(x, y), batch_size=4, shuffle=False)
        model = nn.Linear(1, 1)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.02)
        exp = (
            TorchExperiment("distributed-spec-runner-test")
            .artifacts("artifacts")
            .torch(
                model=model,
                optimizer=optimizer,
                dataloader=dataloader,
                loss_fn=nn.MSELoss(),
                execution=ExecutionConfig(mode="ddp", world_size=2, rank=0),
            )
            .goal(primary_metric="loss", direction="min", target=0.05, max_steps=4)
        )
        result = run_distributed_spec(exp.export_execution_spec())
        self.assertIsInstance(result, DistributedRunResult)
        self.assertEqual(result.requested_world_size, 2)
        self.assertEqual(len(result.completed_ranks), 2)
        self.assertTrue(result.success)
        self.assertEqual([item.rank for item in result.completed_ranks], [0, 1])
        self.assertIsNotNone(result.metric("loss"))
        self.assertEqual(result.metric("loss")["count"], 2.0)
        for item in result.completed_ranks:
            self.assertIsNone(item.error)
            self.assertIn(item.status, {"goal_reached", "max_steps_reached"})
            self.assertEqual(item.state["runtime"]["world_size"], 2.0)
            self.assertEqual(item.state["runtime"]["distributed_supported"], 1.0)
            self.assertEqual(item.state["diagnostics"]["distributed_supported"], True)
            self.assertEqual(
                item.graph["torch_dataset"]["config"]["distributed_sampler"],
                True,
            )

    def test_distributed_spec_reconstructs_agents_and_control_policies(self) -> None:
        model = nn.Linear(1, 1)
        with torch.no_grad():
            model.weight.zero_()
            model.bias.zero_()
        x = torch.zeros(8, 1)
        y = torch.zeros(8, 1)
        exp = (
            TorchExperiment("distributed-agent-spec-test")
            .artifacts("artifacts")
            .torch(
                model=model,
                optimizer=torch.optim.SGD(model.parameters(), lr=0.04),
                dataloader=DataLoader(TensorDataset(x, y), batch_size=2),
                loss_fn=nn.MSELoss(),
                execution=ExecutionConfig(mode="ddp", world_size=2, rank=0, ddp_backend="gloo"),
            )
            .goal(primary_metric="loss", direction="min", max_steps=3)
            .agent(
                CompositeAgent(
                    [
                        AdaptiveLRAgent(
                            patience=1,
                            reduce_factor=0.5,
                            min_lr=0.001,
                            min_delta=1e-4,
                            window=2,
                        ),
                        ReportAgent(),
                    ],
                    name="distributed-adaptive-controller",
                ),
                adapt_policy=True,
                policy_learning_rate=0.2,
            )
            .interventions(InterventionPolicy.learning_rate(max_calls=1, min_lr=0.001, max_lr=0.04))
            .rollback(
                actions={"adjust_learning_rate"},
                monitor_metric="loss",
                window_steps=1,
                max_regression=0.0,
                persist_watch=True,
            )
        )

        result = run_distributed_spec(exp.export_execution_spec())

        self.assertTrue(result.success, msg=[item.error for item in result.completed_ranks])
        self.assertEqual(len(result.completed_ranks), 2)
        for item in result.completed_ranks:
            self.assertEqual(item.state["optimization"]["learning_rate"], 0.02)
            self.assertEqual(item.graph["intervention_policy"]["kind"], "intervention_policy")
            self.assertTrue(item.graph["distributed-adaptive-controller"]["config"]["adapt_policy"])
            self.assertEqual(
                item.graph["rollback_policy"]["config"]["actions"],
                ["adjust_learning_rate"],
            )
            self.assertEqual(
                item.state["diagnostics"]["latest_mutation_outcome"]["action"],
                "adjust_learning_rate",
            )
            self.assertIsNone(item.error)

    def test_registered_custom_agent_is_rebuilt_in_spawned_workers(self) -> None:
        model = nn.Linear(1, 1)
        with torch.no_grad():
            model.weight.zero_()
            model.bias.zero_()
        inputs = torch.zeros(8, 1)
        targets = torch.zeros(8, 1)
        codecs = registered_custom_lr_codecs()
        exp = (
            TorchExperiment("distributed-custom-agent-codec-test")
            .artifacts("artifacts")
            .torch(
                model=model,
                optimizer=torch.optim.SGD(model.parameters(), lr=0.04),
                dataloader=DataLoader(TensorDataset(inputs, targets), batch_size=2),
                loss_fn=nn.MSELoss(),
                execution=ExecutionConfig(mode="ddp", world_size=2, rank=0, ddp_backend="gloo"),
            )
            .goal(primary_metric="loss", direction="min", max_steps=2)
            .agent(RegisteredCustomLRAgent(0.02))
            .interventions(InterventionPolicy.learning_rate(max_calls=1, min_lr=0.001, max_lr=0.04))
        )
        spec = TorchExecutionSpec.from_dict(
            json.loads(json.dumps(exp.export_execution_spec(agent_codecs=codecs).to_dict()))
        )

        with self.assertRaisesRegex(ValueError, "pass agent_codecs explicitly"):
            run_distributed_spec(spec)

        result = run_distributed_spec(spec, agent_codecs=codecs)

        self.assertTrue(result.success, msg=[item.error for item in result.completed_ranks])
        self.assertEqual(len(result.completed_ranks), 2)
        for item in result.completed_ranks:
            self.assertAlmostEqual(item.state["optimization"]["learning_rate"], 0.02)
            self.assertEqual(item.state["diagnostics"]["intervention_counts"]["adjust_learning_rate"], 1)
            self.assertEqual(item.state["history"]["optimization.learning_rate"], [(1, 0.04), (2, 0.02)])
            self.assertEqual(item.graph["intervention_policy"]["kind"], "intervention_policy")

    def test_registered_custom_model_and_agent_run_in_spawned_workers(self) -> None:
        torch.manual_seed(29)
        agent_codecs = registered_custom_lr_codecs()
        model_codecs = registered_custom_model_codecs()
        optimizer_codecs = registered_custom_optimizer_codecs()
        scheduler_codecs = registered_custom_scheduler_codecs()
        loss_codecs = registered_custom_loss_codecs()
        dataset_codecs = registered_custom_dataset_codecs()
        model = RegisteredCustomTorchModel(hidden_size=4)
        optimizer = RegisteredCustomScaledSGD(model.parameters(), lr=0.04, scale=0.75)
        scheduler = RegisteredCustomStepLR(
            optimizer,
            step_size=100,
            gamma=0.5,
            schedule_scale=0.8,
        )
        exp = (
            TorchExperiment("distributed-custom-model-codec-test")
            .artifacts("artifacts")
            .torch(
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                dataloader=DataLoader(
                    RegisteredCustomRegressionDataset(count=12, slope=0.4, intercept=0.1),
                    batch_size=3,
                ),
                loss_fn=RegisteredCustomTorchLoss(scale=1.25),
                execution=ExecutionConfig(mode="ddp", world_size=2, rank=0, ddp_backend="gloo"),
            )
            .goal(primary_metric="loss", direction="min", max_steps=2)
            .agent(RegisteredCustomLRAgent(0.02))
            .interventions(InterventionPolicy.learning_rate(max_calls=1, min_lr=0.001, max_lr=0.04))
        )
        spec = TorchExecutionSpec.from_dict(
            json.loads(
                json.dumps(
                    exp.export_execution_spec(
                        agent_codecs=agent_codecs,
                        model_codecs=model_codecs,
                        optimizer_codecs=optimizer_codecs,
                        scheduler_codecs=scheduler_codecs,
                        loss_codecs=loss_codecs,
                        dataset_codecs=dataset_codecs,
                    ).to_dict()
                )
            )
        )

        with patch("wetrain.torch.distributed.run_distributed_spec") as distributed_runner:
            self.assertIs(
                exp.run_distributed(
                    agent_codecs=agent_codecs,
                    model_codecs=model_codecs,
                    optimizer_codecs=optimizer_codecs,
                    scheduler_codecs=scheduler_codecs,
                    loss_codecs=loss_codecs,
                    dataset_codecs=dataset_codecs,
                ),
                distributed_runner.return_value,
            )
            forwarded_spec = distributed_runner.call_args.args[0]
            self.assertEqual(forwarded_spec.model.codec_id, "tests.registered-custom-torch-model.v1")
            self.assertEqual(
                forwarded_spec.optimizer.codec_id,
                "tests.registered-custom-scaled-sgd.v1",
            )
            self.assertEqual(
                forwarded_spec.scheduler.codec_id,
                "tests.registered-custom-step-lr.v1",
            )
            self.assertEqual(forwarded_spec.agents[0].codec_id, "tests.registered-custom-lr.v1")
            self.assertEqual(forwarded_spec.loss.codec_id, "tests.registered-custom-torch-loss.v1")
            self.assertEqual(
                forwarded_spec.dataset.codec_id,
                "tests.registered-custom-regression-dataset.v1",
            )
            self.assertEqual(forwarded_spec.dataset.tensors, {})

        with self.assertRaisesRegex(ValueError, "pass model_codecs explicitly"):
            run_distributed_spec(spec, agent_codecs=agent_codecs)
        legacy_spec = TorchExecutionSpec.from_dict(spec.to_dict())
        legacy_spec.model.codec_id = None
        with self.assertRaisesRegex(ValueError, "process-local register_module_builder"):
            run_distributed_spec(legacy_spec, agent_codecs=agent_codecs, loss_codecs=loss_codecs)
        with self.assertRaisesRegex(ValueError, "pass loss_codecs explicitly"):
            run_distributed_spec(
                spec,
                agent_codecs=agent_codecs,
                model_codecs=model_codecs,
                optimizer_codecs=optimizer_codecs,
                scheduler_codecs=scheduler_codecs,
            )
        with patch("wetrain.torch.distributed.get_context") as multiprocessing_context:
            with self.assertRaisesRegex(ValueError, "pass optimizer_codecs explicitly"):
                run_distributed_spec(
                    spec,
                    agent_codecs=agent_codecs,
                    model_codecs=model_codecs,
                    loss_codecs=loss_codecs,
                    dataset_codecs=dataset_codecs,
                )
            multiprocessing_context.assert_not_called()
        with patch("wetrain.torch.distributed.get_context") as multiprocessing_context:
            with self.assertRaisesRegex(ValueError, "pass scheduler_codecs explicitly"):
                run_distributed_spec(
                    spec,
                    agent_codecs=agent_codecs,
                    model_codecs=model_codecs,
                    optimizer_codecs=optimizer_codecs,
                    loss_codecs=loss_codecs,
                    dataset_codecs=dataset_codecs,
                )
            multiprocessing_context.assert_not_called()
        with patch("wetrain.torch.distributed.get_context") as multiprocessing_context:
            with self.assertRaisesRegex(ValueError, "pass dataset_codecs explicitly"):
                run_distributed_spec(
                    spec,
                    agent_codecs=agent_codecs,
                    model_codecs=model_codecs,
                    optimizer_codecs=optimizer_codecs,
                    scheduler_codecs=scheduler_codecs,
                    loss_codecs=loss_codecs,
                )
            multiprocessing_context.assert_not_called()
        wrong_loss_codecs = TorchLossCodecRegistry().register(
            "tests.registered-custom-torch-loss.v1",
            RegisteredCustomTorchLoss,
            encode_config=encode_registered_custom_loss,
            build=build_wrong_registered_custom_loss,
        )
        with patch("wetrain.torch.distributed.get_context") as multiprocessing_context:
            with self.assertRaisesRegex(ValueError, "did not preserve its encoded configuration"):
                run_distributed_spec(
                    spec,
                    agent_codecs=agent_codecs,
                    model_codecs=model_codecs,
                    optimizer_codecs=optimizer_codecs,
                    scheduler_codecs=scheduler_codecs,
                    loss_codecs=wrong_loss_codecs,
                    dataset_codecs=dataset_codecs,
                )
            multiprocessing_context.assert_not_called()
        result = run_distributed_spec(
            spec,
            agent_codecs=agent_codecs,
            model_codecs=model_codecs,
            optimizer_codecs=optimizer_codecs,
            scheduler_codecs=scheduler_codecs,
            loss_codecs=loss_codecs,
            dataset_codecs=dataset_codecs,
        )

        self.assertTrue(result.success, msg=[item.error for item in result.completed_ranks])
        self.assertEqual(len(result.completed_ranks), 2)
        for item in result.completed_ranks:
            self.assertAlmostEqual(item.state["optimization"]["learning_rate"], 0.02)
            self.assertEqual(item.state["diagnostics"]["intervention_counts"]["adjust_learning_rate"], 1)
            self.assertTrue(torch.isfinite(torch.tensor(item.state["metrics"]["loss"])))

    def test_distributed_spec_rejects_unknown_agent_before_launch(self) -> None:
        exp = TorchExperiment("distributed-invalid-agent-spec")
        model = nn.Linear(1, 1)
        exp.torch(
            model=model,
            optimizer=torch.optim.SGD(model.parameters(), lr=0.01),
            dataloader=DataLoader(TensorDataset(torch.ones(2, 1), torch.ones(2, 1)), batch_size=2),
            loss_fn=nn.MSELoss(),
            execution=ExecutionConfig(mode="ddp", world_size=2, rank=0, ddp_backend="gloo"),
        )
        spec = exp.export_execution_spec()
        spec.agents.append(TorchAgentSpec(agent_type="arbitrary.module.Agent", config={}))

        with self.assertRaisesRegex(ValueError, "Unsupported built-in Agent type"):
            run_distributed_spec(spec)

    def test_metric_sync_makes_ranks_observe_identical_loss(self) -> None:
        torch.manual_seed(131)
        x = torch.linspace(-1.0, 1.0, 16).unsqueeze(1)
        y = (0.5 * x) + 0.1
        dataloader = DataLoader(TensorDataset(x, y), batch_size=4, shuffle=False)
        model = nn.Linear(1, 1)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.02)
        exp = (
            TorchExperiment("distributed-metric-sync-on")
            .artifacts("artifacts")
            .torch(
                model=model,
                optimizer=optimizer,
                dataloader=dataloader,
                loss_fn=nn.MSELoss(),
                execution=ExecutionConfig(mode="ddp", world_size=2, rank=0, sync_metrics=True),
            )
            .goal(primary_metric="loss", direction="min", target=0.0, max_steps=3)
        )
        result = run_distributed_spec(exp.export_execution_spec())
        self.assertTrue(result.success)
        ranks = {item.rank: item for item in result.completed_ranks}

        losses = [ranks[r].state["metrics"]["loss"] for r in (0, 1)]
        self.assertAlmostEqual(losses[0], losses[1], places=6)
        for r in (0, 1):
            self.assertTrue(ranks[r].state["diagnostics"]["distributed_metric_sync"])
            local = ranks[r].state["diagnostics"]["distributed_local_metrics"]
            self.assertIn("loss", local)
        # Identical synced metrics drive identical stopping decisions across ranks.
        self.assertEqual(ranks[0].status, ranks[1].status)

    def test_metric_sync_can_be_disabled(self) -> None:
        torch.manual_seed(137)
        x = torch.linspace(-1.0, 1.0, 16).unsqueeze(1)
        y = (0.5 * x) + 0.1
        dataloader = DataLoader(TensorDataset(x, y), batch_size=4, shuffle=False)
        model = nn.Linear(1, 1)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.02)
        exp = (
            TorchExperiment("distributed-metric-sync-off")
            .artifacts("artifacts")
            .torch(
                model=model,
                optimizer=optimizer,
                dataloader=dataloader,
                loss_fn=nn.MSELoss(),
                execution=ExecutionConfig(mode="ddp", world_size=2, rank=0, sync_metrics=False),
            )
            .goal(primary_metric="loss", direction="min", target=0.0, max_steps=3)
        )
        result = run_distributed_spec(exp.export_execution_spec())
        self.assertTrue(result.success)
        for item in result.completed_ranks:
            self.assertFalse(item.state["diagnostics"]["distributed_metric_sync"])

    def test_distributed_spec_runner_does_not_mutate_exported_spec(self) -> None:
        torch.manual_seed(103)
        x = torch.linspace(-1.0, 1.0, 8).unsqueeze(1)
        y = (0.2 * x) + 0.05
        dataloader = DataLoader(TensorDataset(x, y), batch_size=4, shuffle=False)
        model = nn.Linear(1, 1)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        exp = (
            TorchExperiment("distributed-spec-immutable-test")
            .artifacts("artifacts")
            .torch(
                model=model,
                optimizer=optimizer,
                dataloader=dataloader,
                loss_fn=nn.MSELoss(),
                execution=ExecutionConfig(mode="ddp", world_size=2, rank=0),
            )
            .goal(primary_metric="loss", direction="min", target=0.05, max_steps=2)
        )
        spec = exp.export_execution_spec()
        self.assertIsNone(spec.execution.init_method)
        result = run_distributed_spec(spec)
        self.assertTrue(result.success)
        self.assertIsNone(spec.execution.init_method)

    def test_torchrun_launcher_builds_command_and_writes_spec(self) -> None:
        torch.manual_seed(104)
        x = torch.linspace(-1.0, 1.0, 8).unsqueeze(1)
        y = (0.4 * x) + 0.1
        dataloader = DataLoader(TensorDataset(x, y), batch_size=4, shuffle=False)
        model = nn.Linear(1, 1)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        exp = (
            TorchExperiment("torchrun-launch-test")
            .artifacts("artifacts")
            .torch(
                model=model,
                optimizer=optimizer,
                dataloader=dataloader,
                loss_fn=nn.MSELoss(),
                execution=ExecutionConfig(mode="ddp", world_size=4, rank=0),
            )
            .goal(primary_metric="loss", direction="min", target=0.05, max_steps=2)
        )
        launch = torchrun_command(
            "train.py",
            spec=exp.export_execution_spec(),
            output_dir=Path("artifacts/launch-test"),
            config=TorchrunLaunchConfig(
                nproc_per_node=4,
                nnodes=2,
                node_rank=1,
                master_addr="127.0.0.1",
                master_port=29501,
            ),
            script_args=["--epochs", "3"],
        )
        self.assertEqual(launch.command[0], "torchrun")
        self.assertIn("--nproc_per_node=4", launch.command)
        self.assertIn("--nnodes=2", launch.command)
        self.assertIn("--node_rank=1", launch.command)
        self.assertIn("--master_addr=127.0.0.1", launch.command)
        self.assertIn("--master_port=29501", launch.command)
        self.assertIn("--wetrain-spec", launch.command)
        self.assertEqual(launch.command[-2:], ["--epochs", "3"])
        self.assertIsNotNone(launch.spec_path)
        self.assertTrue(launch.spec_path.exists())
        self.assertEqual(TorchExecutionSpec.from_json(launch.spec_path).experiment_name, "torchrun-launch-test")

    def test_deepspeed_launcher_builds_command_and_config_file(self) -> None:
        torch.manual_seed(105)
        x = torch.linspace(-1.0, 1.0, 8).unsqueeze(1)
        y = (0.4 * x) + 0.1
        dataloader = DataLoader(TensorDataset(x, y), batch_size=4, shuffle=False)
        model = nn.Linear(1, 1)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
        exp = (
            TorchExperiment("deepspeed-launch-test")
            .artifacts("artifacts")
            .torch(model=model, optimizer=optimizer, dataloader=dataloader, loss_fn=nn.MSELoss())
            .goal(primary_metric="loss", direction="min", target=0.05, max_steps=2)
        )
        launch = deepspeed_command(
            "train.py",
            spec=exp.export_execution_spec(),
            output_dir=Path("artifacts/deepspeed-launch-test"),
            config=DeepSpeedLaunchConfig(
                num_gpus=8,
                num_nodes=2,
                deepspeed_config={"zero_optimization": {"stage": 2}, "train_batch_size": 32},
            ),
        )
        self.assertEqual(launch.command[0], "deepspeed")
        self.assertIn("--num_gpus=8", launch.command)
        self.assertIn("--num_nodes=2", launch.command)
        self.assertIn("--deepspeed", launch.command)
        self.assertIn("--deepspeed_config", launch.command)
        self.assertIsNotNone(launch.config_path)
        self.assertTrue(launch.config_path.exists())
        config = json.loads(launch.config_path.read_text(encoding="utf-8"))
        self.assertEqual(config["zero_optimization"]["stage"], 2)
        self.assertIsNotNone(launch.spec_path)
        self.assertEqual(TorchExecutionSpec.from_json(launch.spec_path).optimizer.optimizer_type, "AdamW")

    def test_run_distributed_with_env_init_method(self) -> None:
        torch.manual_seed(141)
        x = torch.linspace(-1.0, 1.0, 16).unsqueeze(1)
        y = (0.5 * x) + 0.1
        dataloader = DataLoader(TensorDataset(x, y), batch_size=4, shuffle=False)
        model = nn.Linear(1, 1)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.02)
        # Parent .torch() must not require MASTER_* — env:// is applied on the
        # exported spec before spawning workers (torchrun-compatible path).
        exp = (
            TorchExperiment("distributed-env-init")
            .artifacts("artifacts")
            .torch(
                model=model,
                optimizer=optimizer,
                dataloader=dataloader,
                loss_fn=nn.MSELoss(),
                execution=ExecutionConfig(mode="ddp", world_size=2, rank=0, ddp_backend="gloo"),
            )
            .goal(primary_metric="loss", direction="min", target=0.05, max_steps=3)
        )
        spec = exp.export_execution_spec()
        spec.execution.init_method = "env://"
        spec.execution.strict_distributed = True
        result = run_distributed_spec(spec, timeout_seconds=120.0)
        self.assertTrue(result.success, msg=[item.error for item in result.completed_ranks])
        self.assertEqual(result.requested_world_size, 2)
        for item in result.completed_ranks:
            self.assertIsNone(item.error)
            self.assertEqual(item.state["runtime"]["distributed_supported"], 1.0)
            self.assertEqual(item.state["diagnostics"]["distributed_supported"], True)

    def test_run_distributed_convenience_wrapper(self) -> None:
        torch.manual_seed(142)
        x = torch.linspace(-1.0, 1.0, 12).unsqueeze(1)
        y = (0.3 * x) + 0.2
        dataloader = DataLoader(TensorDataset(x, y), batch_size=4, shuffle=False)
        model = nn.Linear(1, 1)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.02)
        exp = (
            TorchExperiment("distributed-run-wrapper")
            .artifacts("artifacts")
            .torch(
                model=model,
                optimizer=optimizer,
                dataloader=dataloader,
                loss_fn=nn.MSELoss(),
                execution=ExecutionConfig(mode="ddp", world_size=2, rank=0, ddp_backend="gloo"),
            )
            .goal(primary_metric="loss", direction="min", target=0.05, max_steps=2)
        )
        result = exp.run_distributed(timeout_seconds=120.0)
        self.assertTrue(result.success, msg=[item.error for item in result.completed_ranks])
