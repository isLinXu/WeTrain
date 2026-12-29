"""Decorator API for zero-friction WeTrain integration.

Provides ``@wetrain.observe`` and ``@wetrain.autotrain`` decorators
that wrap existing training functions without modifying their bodies.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import wraps
from typing import Any, cast

from ..agents import BaseAgent
from ..core.bridge import TERMINAL_STATUSES, GenericTrainingBridge
from ..core.goal import Goal
from ..core.graph import Graph
from ..governance import InterventionPolicy

AgentLike = Callable[[], list[BaseAgent]] | list[BaseAgent] | None


def observe(
    *,
    experiment_name: str = "decorated-experiment",
    primary_metric: str = "loss",
    direction: str = "min",
    target: float | None = None,
    max_steps: int | None = None,
    agents: AgentLike = None,
    interventions: dict[str, Any] | None = None,
    rollback: dict[str, Any] | None = None,
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Decorator that wraps a training step function with WeTrain observation.

    The decorated function receives an additional ``wetrain_bridge`` keyword
    argument that is the active ``GenericTrainingBridge``.  Each call is treated
    as one training step and observed automatically.

    Example::

        @observe(experiment_name="demo", primary_metric="loss", max_steps=100)
        def train_step(bridge, batch):
            loss = model(batch)
            return {"loss": loss.item()}

    """

    def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
        goal = Goal(primary_metric=primary_metric, direction=direction, target=target, max_steps=max_steps or 1000)
        bridge = GenericTrainingBridge(
            experiment_name=experiment_name,
            graph=Graph(),
            goal=goal,
        )

        if interventions is not None:
            policy_type = interventions.get("type", "learning_rate")
            if policy_type == "learning_rate":
                bridge.intervention_policy = InterventionPolicy.learning_rate(
                    max_calls=interventions.get("max_calls", 10),
                    cooldown_steps=interventions.get("cooldown_steps", 5),
                    min_lr=interventions.get("min_lr", 1e-6),
                    max_lr=interventions.get("max_lr", 0.2),
                    max_relative_change=interventions.get("max_relative_change"),
                )

        if rollback is not None:
            from ..governance.rollback import RollbackPolicy

            bridge.rollback_policy = RollbackPolicy(
                monitor_metric=rollback.get("monitor_metric", primary_metric),
                window_steps=rollback.get("window_steps", 5),
                max_regression=rollback.get("max_regression", 0.1),
                persist_watch=bool(rollback.get("persist_watch", False)),
                magnitude_guard_factor=rollback.get("magnitude_guard_factor", 10.0),
            )

        _resolve_agents(bridge, agents)

        @wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            # Reject before calling user code: a stop exception after fn cannot
            # undo an optimizer update. Also honor the failed-restore latch.
            bridge._require_checkpoint_recovery()
            if bridge._finished or bridge.state.status in TERMINAL_STATUSES | {"error"}:
                raise RuntimeError(f"WeTrain stop signal: {bridge.state.status}")
            if "wetrain_bridge" not in kwargs:
                args = (bridge,) + tuple(args)
            else:
                kwargs["wetrain_bridge"] = bridge
            result = fn(*args, **kwargs)
            metrics: dict[str, Any] = {}
            optimization: dict[str, Any] = {}
            if isinstance(result, dict):
                metrics = result.get("metrics", result)
                optimization = result.get("optimization", {})
            step_result = bridge.observe_step(
                step=bridge.state.step + 1,
                metrics=metrics,
                optimization=optimization,
            )
            if step_result.should_stop:
                raise RuntimeError(f"WeTrain stop signal: {step_result.state.status}")
            return result

        cast(Any, wrapper)._wetrain_bridge = bridge
        return wrapper

    return decorator


def autotrain(
    *,
    experiment_name: str = "autotrain-decorated",
    candidate_learning_rates: list[float] | None = None,
    primary_metric: str = "loss",
    direction: str = "min",
    max_steps: int = 20,
    seed: int = 0,
    device: str = "auto",
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Decorator that wraps a model-builder function with AutoTrain.

    The decorated function should return a ``(model, dataloader, loss_fn)``
    tuple of fresh objects. The builder is called once per candidate, so models,
    loaders and losses stay paired and no trained model is reused by the wrapper.
    Each candidate resets Python, NumPy (when installed), and PyTorch global
    RNGs to ``seed`` before the builder runs, then restores the caller's RNG
    state. Factories using private generators must seed those explicitly.

    Example::

        @autotrain(candidate_learning_rates=[0.1, 0.01])
        def build_training():
            model = nn.Linear(10, 1)
            dataloader = DataLoader(...)
            return model, dataloader, nn.MSELoss()

    """
    from torch.optim import AdamW

    from ..autotrain import TorchAutoTrainConfig, run_torch_autotrain

    def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
        @wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            training: dict[str, Any] = {}

            def build_model() -> Any:
                # AutoTrain calls model_factory first for each candidate. Build
                # the whole bundle once, then supply its matching loader/loss.
                model, dataloader, loss_fn = fn(*args, **kwargs)
                training.update(dataloader=dataloader, loss_fn=loss_fn)
                return model

            cfg = TorchAutoTrainConfig(
                name=experiment_name,
                primary_metric=primary_metric,
                direction=direction,
                max_steps=max_steps,
                seed=seed,
                candidate_learning_rates=candidate_learning_rates or [0.1, 0.03, 0.01],
                device=device,
            )
            return run_torch_autotrain(
                model_factory=build_model,
                dataloader_factory=lambda: training["dataloader"],
                loss_factory=lambda: training["loss_fn"],
                optimizer_factory=lambda params, lr: AdamW(params, lr=lr),
                config=cfg,
            )

        return wrapper

    return decorator


def _resolve_agents(bridge: GenericTrainingBridge, agents: AgentLike) -> None:
    if agents is None:
        return
    if callable(agents):
        agents = agents()
    if agents is not None:
        bridge.agents = list(agents)
