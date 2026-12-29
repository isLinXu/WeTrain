from __future__ import annotations

import json
import random
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from importlib import import_module
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.optim import Optimizer
from torch.utils.data import DataLoader

from ..agents import AdaptiveLRAgent, BaseAgent
from ..core.execution import ExecutionConfig
from ..core.runtime import RuntimeResult
from ..governance import InterventionPolicy
from ..ops.readiness import ProductionReadinessChecker, ProductionReadinessReport
from ..orchestration.agent_safety import EarlyStoppingAgent, GradientHealthAgent, WarmupLRAgent
from ..research import AutoResearchLoop, ResearchProposal, ResearchQuestion
from ..torch.torch_backend import TorchExperiment
from .proposals import adaptive_lr_proposals, initial_lr_proposals
from .types import TorchAutoTrainConfig, TorchAutoTrainResult

ModelFactory = Callable[[], nn.Module]
DataloaderFactory = Callable[[], DataLoader[Any]]
LossFactory = Callable[[], nn.Module]
OptimizerFactory = Callable[[Iterable[nn.Parameter], float], Optimizer]
AgentFactory = Callable[[ResearchProposal, TorchAutoTrainConfig], Iterable[BaseAgent]]
SchedulerFactory = Callable[[Optimizer], Any | None]


def resolve_torch_device(device: str = "auto", *, prefer_mps: bool = True) -> str:
    """Resolve an AutoTrain device string for local torch runs."""

    if device != "auto":
        return device
    if prefer_mps and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def run_torch_autotrain(
    *,
    model_factory: ModelFactory,
    dataloader_factory: DataloaderFactory,
    loss_factory: LossFactory,
    optimizer_factory: OptimizerFactory,
    scheduler_factory: SchedulerFactory | None = None,
    execution: ExecutionConfig | None = None,
    config: TorchAutoTrainConfig | None = None,
    agent_factory: AgentFactory | None = None,
) -> TorchAutoTrainResult:
    """Run a compact AutoResearch loop over torch learning-rate candidates."""

    cfg = config or TorchAutoTrainConfig()
    device = resolve_torch_device(cfg.device, prefer_mps=cfg.prefer_mps)
    runtime_results: dict[str, RuntimeResult] = {}
    question = ResearchQuestion(
        text=f"Which learning rate best optimizes {cfg.primary_metric}?",
        primary_metric=cfg.primary_metric,
        direction=cfg.direction,
        target=cfg.target,
        selection_metric=cfg.selection_metric,
        tags=["autotrain", "torch"],
    )
    proposals = initial_lr_proposals(cfg)

    def runner(proposal: ResearchProposal) -> dict[str, object]:
        # Every proposal starts from the same process RNG streams so candidate
        # order does not change initialization, default loader shuffling, or
        # other global-random behavior. Restore the caller's streams afterward.
        with _candidate_rng(cfg.seed):
            runtime_result = _run_torch_candidate(
                proposal=proposal,
                config=cfg,
                device=device,
                model_factory=model_factory,
                dataloader_factory=dataloader_factory,
                loss_factory=loss_factory,
                optimizer_factory=optimizer_factory,
                scheduler_factory=scheduler_factory,
                execution=execution,
                agent_factory=agent_factory,
            )
        runtime_results[proposal.id] = runtime_result
        readiness = _readiness_from_result(runtime_result)
        metric = runtime_result.state.metric(cfg.primary_metric)
        return {
            "proposal_id": proposal.id,
            "label": proposal.id,
            "variant": proposal.variant,
            "metric": metric,
            "best_metric": runtime_result.state.best_metric,
            "status": runtime_result.state.status,
            "artifact_manifest": _artifact_manifest(runtime_result),
            "readiness_ready": readiness.ready,
            "readiness_score": readiness.score,
            "metadata": {
                "device": device,
                "final_learning_rate": runtime_result.state.learning_rate,
                "early_stopped": bool(runtime_result.state.diagnostics.get("early_stopped", False)),
            },
        }

    report = AutoResearchLoop(
        question=question,
        runner=runner,
        initial_proposals=proposals,
        proposal_generator=lambda context: adaptive_lr_proposals(context, cfg),
        name=cfg.name,
        max_rounds=cfg.max_rounds,
        max_proposals_per_round=cfg.max_proposals_per_round,
        output_dir=Path(cfg.artifact_root) / cfg.name / "research",
    ).run()
    return TorchAutoTrainResult(report=report, runtime_results=runtime_results, device=device, config=cfg)


@contextmanager
def _candidate_rng(seed: int) -> Iterator[None]:
    """Seed common process RNGs for one candidate and restore caller state."""

    python_state = random.getstate()
    np: Any = None
    try:
        np = import_module("numpy")
    except ImportError:  # NumPy is optional for the core Torch API.
        pass
    numpy_state = np.random.get_state() if np is not None else None
    torch_state = torch.random.get_rng_state().clone()
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None

    mps = getattr(torch, "mps", None)
    mps_get_state = getattr(mps, "get_rng_state", None)
    mps_set_state = getattr(mps, "set_rng_state", None)
    mps_available = bool(
        hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    )
    mps_state = mps_get_state().clone() if mps_available and callable(mps_get_state) else None

    try:
        random.seed(seed)
        if np is not None:
            np.random.seed(seed % (2**32))
        torch.manual_seed(seed)
        if cuda_states is not None:
            torch.cuda.manual_seed_all(seed)
        mps_seed = getattr(mps, "manual_seed", None)
        if mps_state is not None and callable(mps_seed):
            mps_seed(seed)
        yield
    finally:
        random.setstate(python_state)
        if np is not None and numpy_state is not None:
            np.random.set_state(numpy_state)
        torch.random.set_rng_state(torch_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)
        if mps_state is not None and callable(mps_set_state):
            mps_set_state(mps_state)


def _run_torch_candidate(
    *,
    proposal: ResearchProposal,
    config: TorchAutoTrainConfig,
    device: str,
    model_factory: ModelFactory,
    dataloader_factory: DataloaderFactory,
    loss_factory: LossFactory,
    optimizer_factory: OptimizerFactory,
    scheduler_factory: SchedulerFactory | None,
    execution: ExecutionConfig | None,
    agent_factory: AgentFactory | None,
) -> RuntimeResult:
    lr = float(proposal.variant["learning_rate"])
    model = model_factory()
    optimizer = optimizer_factory(model.parameters(), lr)
    scheduler = scheduler_factory(optimizer) if scheduler_factory is not None else None
    experiment = (
        TorchExperiment(f"{config.name}-{proposal.id}")
        .torch(
            model=model,
            optimizer=optimizer,
            dataloader=dataloader_factory(),
            loss_fn=loss_factory(),
            scheduler=scheduler,
            device=device,
            execution=execution,
        )
        .goal(
            primary_metric=config.primary_metric,
            direction=config.direction,
            target=config.target,
            max_steps=config.max_steps,
        )
        .artifacts(Path(config.artifact_root) / config.name / "runs")
        .state_history(max_points=config.history_max_points)
        .timeline(max_events=config.timeline_max_events)
    )
    experiment.enable_checkpoints = config.enable_checkpoints
    experiment.enable_memory = config.enable_memory
    if _has_lr_agents(config):
        max_lr = max(config.candidate_learning_rates) * max(2.0, max(config.adaptive_lr_factors, default=1.0))
        experiment.interventions(
            InterventionPolicy.learning_rate(
                max_calls=max(config.max_steps, 1),
                cooldown_steps=0,
                min_lr=1e-8,
                max_lr=max_lr,
                max_relative_change=None,
            )
        )
    for agent in _candidate_agents(proposal, config, agent_factory):
        experiment.agent(agent)
    return experiment.run()


def _candidate_agents(
    proposal: ResearchProposal,
    config: TorchAutoTrainConfig,
    agent_factory: AgentFactory | None,
) -> list[BaseAgent]:
    if agent_factory is not None:
        return list(agent_factory(proposal, config))
    lr = float(proposal.variant["learning_rate"])
    agents: list[BaseAgent] = []
    if config.warmup_steps > 0:
        agents.append(WarmupLRAgent(config.warmup_steps, start_lr=lr / 10.0, target_lr=lr))
    if config.adaptive_lr_patience is not None:
        agents.append(AdaptiveLRAgent(patience=config.adaptive_lr_patience))
    if config.gradient_max_norm is not None:
        agents.append(GradientHealthAgent(max_gradient_norm=config.gradient_max_norm))
    if config.early_stopping_patience is not None:
        agents.append(
            EarlyStoppingAgent(
                metric=config.primary_metric,
                direction=config.direction,
                patience=config.early_stopping_patience,
                min_steps=max(config.early_stopping_patience, config.warmup_steps),
            )
        )
    return agents


def _artifact_manifest(result: RuntimeResult) -> str | None:
    node = result.graph.nodes.get("artifact_manifest")
    if node is None:
        return None
    value = node.config.get("path")
    return str(value) if value is not None else None


def _readiness_from_result(result: RuntimeResult) -> ProductionReadinessReport:
    path = _artifact_manifest(result)
    if path is None:
        return ProductionReadinessChecker().check_manifest(
            {"status": result.state.status},
            target="autotrain-result",
        )
    with open(path, encoding="utf-8") as handle:
        return ProductionReadinessChecker().check_manifest(
            json.load(handle),
            target=path,
        )


def _has_lr_agents(config: TorchAutoTrainConfig) -> bool:
    return (
        config.warmup_steps > 0
        or config.adaptive_lr_patience is not None
        or config.gradient_max_norm is not None
    )
