"""PyTorch backend for WeTrain — thin re-export shim + TorchExperiment.

This module re-exports from the decomposed sub-modules for backward
compatibility.  All new code should import from the specific sub-modules
(``torch_utils``, ``torch_distributed``, ``torch_adapter``) directly.
"""

from __future__ import annotations

from collections.abc import Sized
from typing import Any, cast

from torch import nn
from torch.optim import Optimizer
from torch.utils.data import DataLoader, RandomSampler, SequentialSampler, TensorDataset, default_collate
from torch.utils.data.distributed import DistributedSampler

from ..core.events import EventLog
from ..core.execution import ExecutionConfig
from ..core.experiment import Experiment
from ..core.runtime import Runtime, RuntimeContext
from ..ops.learning_rate import normalize_learning_rate, set_group_learning_rates
from ..ops.specs import (
    ArtifactConfig,
    TorchDatasetSpec,
    TorchExecutionSpec,
    TorchLossSpec,
    TorchModelSpec,
    TorchOptimizerSpec,
    TorchSchedulerSpec,
    _validate_json_value,
)
from ..orchestration.coordination import RuntimeAgentCoordinator
from .data_state import DataStateProvider, GeneratorStateBundle
from .torch_adapter import TorchComponents, TorchRuntimeAdapter
from .torch_agent_spec import TorchAgentCodecRegistry
from .torch_dataset_codec import (
    TorchDatasetCodecRegistry,
    dataset_codec_config,
    dataset_length,
    qualified_dataset_type,
)
from .torch_distributed import TorchDistributedTransport
from .torch_loss_codec import (
    TorchLossCodecRegistry,
    loss_codec_config,
    qualified_loss_type,
    validate_rebuilt_loss,
)
from .torch_model_codec import TorchModelCodecRegistry, model_codec_config, qualified_model_type
from .torch_optimizer_codec import (
    TorchOptimizerCodecRegistry,
    optimizer_codec_config,
    optimizer_parameter_groups,
    qualified_optimizer_type,
)
from .torch_scheduler_codec import (
    TorchSchedulerCodecRegistry,
    qualified_scheduler_type,
    scheduler_codec_config,
)
from .torch_utils import (
    SampleWeightFn,
    _activation_mean,
    _batch_size,
    _coerce_loss_strategy,
    _export_optimizer_kwargs,
    _gradient_norm,
    _move_batch_to_device,
    _parameter_norm,
    _serialize_torch_value,
)


def _detect_device_from_model(model: nn.Module) -> str:
    """P1 fix: infer the device from the model's first parameter.

    If the user has already done ``model.to("mps")`` or ``model.to("cuda")``,
    we pick up that device automatically, avoiding the need to also pass
    ``device="mps"`` to ``.torch()``. Falls back to ``"cpu"`` for parameter-
    free models.
    """
    try:
        params = list(model.parameters())
        if params:
            return str(params[0].device)
    except Exception:  # noqa: BLE001
        pass
    return "cpu"


def _export_sampler_shuffle(loader: DataLoader[Any]) -> bool:
    """Extract supported sampling intent; never silently replace a custom policy."""
    sampler = loader.sampler
    if type(sampler) is SequentialSampler:
        return False
    if type(sampler) is RandomSampler:
        if not sampler.replacement and sampler.num_samples == len(cast(Sized, loader.dataset)):
            return True
    if type(sampler) is DistributedSampler:
        # ExecutionConfig owns rank/world-size. Non-default seed/tail policies
        # cannot currently be represented by the spec's shuffle flag.
        if sampler.seed == 0 and not sampler.drop_last:
            return bool(sampler.shuffle)
    raise ValueError(
        "Execution spec export supports SequentialSampler, full non-replacement "
        "RandomSampler, and DistributedSampler with seed=0 and drop_last=False; "
        "custom sampling policies require an explicit execution factory."
    )


def _validate_dataloader_spec_support(loader: DataLoader[Any]) -> int:
    """Reject DataLoader hooks whose behavior is not represented by the spec."""
    batch_size = loader.batch_size
    if batch_size is None:
        raise ValueError("Execution specs do not support custom batch_sampler policies.")
    if loader.collate_fn is not default_collate:
        raise ValueError("Execution specs do not support custom collate_fn; encode the batch shape in the Dataset.")
    if loader.worker_init_fn is not None:
        raise ValueError("Execution specs do not support custom worker_init_fn hooks.")
    if loader.multiprocessing_context is not None:
        raise ValueError("Execution specs do not support a custom DataLoader multiprocessing_context.")
    if loader.generator is not None or getattr(loader.sampler, "generator", None) is not None:
        raise ValueError(
            "Execution specs do not preserve explicit DataLoader or sampler generator state; "
            "use a DataStateProvider for resumable data order."
        )
    return batch_size

# Re-export for backward compatibility — external code that imports
# ``from wetrain.torch_backend import X`` must continue to work.
__all__ = [
    "SampleWeightFn",
    "DataStateProvider",
    "GeneratorStateBundle",
    "TorchComponents",
    "TorchDistributedTransport",
    "TorchExperiment",
    "TorchRuntimeAdapter",
    "_activation_mean",
    "_batch_size",
    "_coerce_loss_strategy",
    "_export_optimizer_kwargs",
    "_gradient_norm",
    "_move_batch_to_device",
    "_parameter_norm",
    "_serialize_torch_value",
]


class TorchExperiment(Experiment):
    """Experiment subclass that wires native PyTorch components into the runtime."""

    def __init__(self, name: str) -> None:
        super().__init__(name=name)
        self._torch_adapter: TorchRuntimeAdapter | None = None
        self._torch_components: TorchComponents | None = None

    def torch(
        self,
        *,
        model: nn.Module,
        optimizer: Optimizer,
        dataloader: DataLoader[Any],
        loss_fn: nn.Module,
        scheduler: Any | None = None,
        device: str | None = None,
        use_amp: bool = False,
        use_compile: bool = False,
        compile_backend: str | None = None,
        execution: ExecutionConfig | None = None,
        sample_weight_fn: SampleWeightFn | None = None,
        loss_strategy: Any | None = None,
        auxiliary_loss_weights: dict[str, float] | None = None,
        auxiliary_loss_default_weight: float = 1.0,
        checkpoint_factories: dict[str, Any] | None = None,
        data_state_provider: DataStateProvider | None = None,
        capture_rng_state: bool = False,
        max_grad_norm: float | None = None,
        replay_worker_rng_state: bool = False,
    ) -> "TorchExperiment":
        # P1 fix: auto-detect device from model parameters when not specified.
        # Previously device defaulted to "cpu" and the user had to explicitly
        # pass device="mps"/"cuda" even after model.to(device). Now we infer
        # the device from the model's first parameter, matching user intent.
        if device is None:
            device = _detect_device_from_model(model)
        initial_lr = float(optimizer.param_groups[0]["lr"])
        global_min_lr = min(1e-6, initial_lr * 0.01)
        components = TorchComponents(
            model=model,
            optimizer=optimizer,
            dataloader=dataloader,
            loss_fn=loss_fn,
            scheduler=scheduler,
            device=device,
            use_amp=use_amp,
            use_compile=use_compile,
            compile_backend=compile_backend,
            execution=execution,
            sample_weight_fn=sample_weight_fn,
            loss_strategy=_coerce_loss_strategy(loss_strategy),
            min_lr=global_min_lr,
            auxiliary_loss_weights=auxiliary_loss_weights,
            auxiliary_loss_default_weight=auxiliary_loss_default_weight,
            checkpoint_factories=checkpoint_factories,
            data_state_provider=data_state_provider,
            capture_rng_state=capture_rng_state,
            max_grad_norm=max_grad_norm,
            replay_worker_rng_state=replay_worker_rng_state,
        )
        self._torch_components = components
        self._torch_adapter = TorchRuntimeAdapter(components)
        self.model("torch_model", backend="pytorch", module=model.__class__.__name__, device=device)
        # P0 fix: record a global min_lr floor on the optimizer graph node.
        # MutationHandler.set_learning_rate clamps against this, preventing any
        # agent (or coordination merge) from driving LR below a sane minimum.
        # The floor defaults to 1e-6 or 0.01× the initial LR, whichever is smaller.
        self.optimizer(
            optimizer.__class__.__name__.lower(),
            learning_rate=initial_lr,
            scheduler=(scheduler.__class__.__name__ if scheduler is not None else ""),
        )
        optimizer_config: dict[str, Any] = {"min_lr": global_min_lr}
        if max_grad_norm is not None:
            optimizer_config["max_grad_norm"] = self._torch_adapter.components.max_grad_norm
        self.graph.mutate_node("optimizer", **optimizer_config)
        self.graph.mutate_node(
            "torch_model",
            module_names=[name for name, _ in model.named_modules()],
            parameter_names=[name for name, _ in model.named_parameters()],
            active_adapters={},
            amp_enabled=use_amp,
            compile_enabled=use_compile,
            compile_backend=compile_backend or "",
            execution_mode=(execution.mode if execution is not None else "single"),
            execution_world_size=(execution.world_size if execution is not None else 1),
            execution_metric_sync=(execution.sync_metrics if execution is not None else True),
            model_dtype=str(next(model.parameters()).dtype),
        )
        active_loader = components.dataloader
        from torch.utils.data.distributed import DistributedSampler

        sampler = getattr(active_loader, "sampler", None)
        dataset_kwargs: dict[str, Any] = {
            "backend": "pytorch",
            "dataset_type": active_loader.dataset.__class__.__name__,
            "batch_size": active_loader.batch_size or 1,
            "difficulty_scale": 1.0,
            "hard_sample_weight": 1.0,
            "distributed_sampler": isinstance(sampler, DistributedSampler),
        }
        if isinstance(sampler, DistributedSampler) and execution is not None:
            dataset_kwargs["sampler_rank"] = execution.rank
            dataset_kwargs["sampler_world_size"] = execution.world_size
        self.dataset("torch_dataset", **dataset_kwargs)
        self.metric("loss")
        return self

    def export_execution_spec(
        self,
        *,
        agent_codecs: TorchAgentCodecRegistry | None = None,
        model_codecs: TorchModelCodecRegistry | None = None,
        optimizer_codecs: TorchOptimizerCodecRegistry | None = None,
        scheduler_codecs: TorchSchedulerCodecRegistry | None = None,
        loss_codecs: TorchLossCodecRegistry | None = None,
        dataset_codecs: TorchDatasetCodecRegistry | None = None,
    ) -> TorchExecutionSpec:
        if self._torch_components is None:
            raise ValueError("TorchExperiment must be configured with `.torch(...)` before exporting a spec.")
        torch_adapter = self._torch_adapter
        if torch_adapter is None:
            raise ValueError("TorchExperiment runtime adapter is unavailable while exporting an execution spec.")
        dataloader = self._torch_components.dataloader
        batch_size = _validate_dataloader_spec_support(dataloader)
        dataset = dataloader.dataset
        dataset_codec = dataset_codecs.codec_for_dataset(dataset) if dataset_codecs is not None else None
        data_length = dataset_length(dataset)
        if dataset_codec is not None:
            dataset_type = qualified_dataset_type(type(dataset))
            dataset_config = dataset_codec_config(dataset_codec, dataset)
            serialized_tensors: dict[str, Any] = {}
        elif type(dataset) is TensorDataset:
            if len(dataset.tensors) != 2:
                raise ValueError(
                    "Built-in TensorDataset spec export expects exactly (inputs, targets); "
                    "register a TorchDatasetCodec for custom batch structures."
                )
            names = ["inputs", "targets"]
            serialized_tensors = {
                name: {
                    "dtype": str(tensor.dtype),
                    "shape": list(tensor.shape),
                    "values": tensor.detach().cpu().tolist(),
                }
                for name, tensor in zip(names, dataset.tensors, strict=True)
            }
            dataset_type = "TensorDataset"
            dataset_config = {}
        else:
            raise ValueError(
                f"Torch execution specs require a registered TorchDatasetCodec for custom dataset "
                f"{qualified_dataset_type(type(dataset))}."
            )

        execution = self._torch_components.execution or ExecutionConfig()
        runtime_config: dict[str, Any] = {
            "device": self._torch_components.device,
            "use_amp": self._torch_components.use_amp,
            "use_compile": self._torch_components.use_compile,
            "compile_backend": self._torch_components.compile_backend,
        }
        if self._torch_components.max_grad_norm is not None:
            runtime_config["max_grad_norm"] = self._torch_components.max_grad_norm
        from ..governance.rollback import RollbackPolicy
        from ..ops.spec_runner import LOSS_BUILDERS
        from .torch_agent_spec import export_agent_spec

        if self.intervention_policy is not None:
            self.intervention_policy.validate()
        optimizer = self._torch_components.optimizer
        optimizer_codec = optimizer_codecs.codec_for_optimizer(optimizer) if optimizer_codecs is not None else None
        if optimizer_codec is not None:
            optimizer_type = qualified_optimizer_type(type(optimizer))
            optimizer_config = optimizer_codec_config(optimizer_codec, optimizer)
            optimizer_groups = optimizer_parameter_groups(optimizer, self._torch_components.model)
            optimizer_state = _serialize_torch_value(optimizer.state_dict())
            _validate_json_value(optimizer_state, f"TorchOptimizerSpec[{optimizer_codec.codec_id}].state_dict")
            optimizer_init_kwargs: dict[str, Any] = {}
        else:
            optimizer_type = optimizer.__class__.__name__
            optimizer_config = {}
            optimizer_groups = []
            optimizer_state = _serialize_torch_value(optimizer.state_dict())
            optimizer_init_kwargs = _export_optimizer_kwargs(optimizer)
        scheduler = self._torch_components.scheduler
        scheduler_spec: TorchSchedulerSpec | None = None
        if scheduler is not None:
            if scheduler.optimizer is not optimizer:
                raise ValueError("Torch execution spec requires its scheduler to be bound to the experiment optimizer")
            scheduler_codec = scheduler_codecs.codec_for_scheduler(scheduler) if scheduler_codecs is not None else None
            if scheduler_codec is not None:
                scheduler_type = qualified_scheduler_type(type(scheduler))
                scheduler_config = scheduler_codec_config(scheduler_codec, scheduler)
                scheduler_kwargs: dict[str, Any] = {}
                scheduler_state = _serialize_torch_value(scheduler.state_dict())
                _validate_json_value(
                    scheduler_state,
                    f"TorchSchedulerSpec[{scheduler_codec.codec_id}].state_dict",
                )
            else:
                from ..ops.spec_runner import SCHEDULER_BUILDERS

                if type(scheduler) not in SCHEDULER_BUILDERS.values():
                    raise ValueError(
                        "Torch execution specs require a registered TorchSchedulerCodec for custom scheduler "
                        f"{qualified_scheduler_type(type(scheduler))}."
                    )
                scheduler_type = type(scheduler).__name__
                scheduler_config = {}
                scheduler_kwargs = torch_adapter._extract_scheduler_init_kwargs(scheduler)
                scheduler_state = _serialize_torch_value(scheduler.state_dict())
            scheduler_spec = TorchSchedulerSpec(
                scheduler_type=scheduler_type,
                init_kwargs=scheduler_kwargs,
                state_dict=scheduler_state,
                codec_id=scheduler_codec.codec_id if scheduler_codec is not None else None,
                codec_config=scheduler_config,
            )
        loss_fn = self._torch_components.loss_fn
        loss_codec = loss_codecs.codec_for_loss(loss_fn) if loss_codecs is not None else None
        if loss_codec is not None:
            validate_rebuilt_loss(loss_fn, loss_codec)
            loss_type = qualified_loss_type(type(loss_fn))
            loss_kwargs = loss_codec_config(loss_codec, loss_fn)
            loss_state_dict = {
                name: _serialize_torch_value(tensor)
                for name, tensor in loss_fn.state_dict().items()
            }
        else:
            if type(loss_fn) not in LOSS_BUILDERS.values():
                raise ValueError(
                    f"Torch execution specs require a registered TorchLossCodec for custom loss "
                    f"{qualified_loss_type(type(loss_fn))}."
                )
            loss_type = loss_fn.__class__.__name__
            loss_kwargs = self._extract_loss_init_kwargs(loss_fn)
            loss_state_dict = {}
        return TorchExecutionSpec(
            experiment_name=self.name,
            goal=self.goal_config,
            model=self._extract_model_spec(self._torch_components.model, model_codecs=model_codecs),
            optimizer=TorchOptimizerSpec(
                optimizer_type=optimizer_type,
                init_kwargs=optimizer_init_kwargs,
                state_dict=optimizer_state,
                codec_id=optimizer_codec.codec_id if optimizer_codec is not None else None,
                codec_config=optimizer_config,
                parameter_groups=optimizer_groups,
            ),
            scheduler=scheduler_spec,
            loss=TorchLossSpec(
                loss_type=loss_type,
                init_kwargs=loss_kwargs,
                codec_id=loss_codec.codec_id if loss_codec is not None else None,
                state_dict=loss_state_dict,
            ),
            dataset=TorchDatasetSpec(
                dataset_type=dataset_type,
                tensors=serialized_tensors,
                batch_size=batch_size,
                shuffle=_export_sampler_shuffle(dataloader),
                drop_last=dataloader.drop_last,
                config=self.graph.get("torch_dataset").config,
                codec_id=dataset_codec.codec_id if dataset_codec is not None else None,
                codec_config=dataset_config,
                length=data_length,
                num_workers=dataloader.num_workers,
                pin_memory=dataloader.pin_memory,
                timeout=dataloader.timeout,
                persistent_workers=dataloader.persistent_workers,
                prefetch_factor=dataloader.prefetch_factor,
                pin_memory_device=getattr(dataloader, "pin_memory_device", ""),
                in_order=getattr(dataloader, "in_order", True),
            ),
            execution=execution,
            agents=[export_agent_spec(agent, agent_codecs=agent_codecs) for agent in self.agents],
            intervention_policy=self.intervention_policy,
            rollback_policy=(
                RollbackPolicy.from_dict(self.rollback_policy)
                if self.rollback_policy is not None
                else None
            ),
            runtime=runtime_config,
            artifacts=ArtifactConfig(
                root=str(self.artifact_dir),
                enable_checkpoints=self.enable_checkpoints,
                enable_memory=self.enable_memory,
            ),
        )

    def run_distributed(
        self,
        *,
        timeout_seconds: float = 120.0,
        aggregation_config: Any | None = None,
        agent_codecs: TorchAgentCodecRegistry | None = None,
        model_codecs: TorchModelCodecRegistry | None = None,
        optimizer_codecs: TorchOptimizerCodecRegistry | None = None,
        scheduler_codecs: TorchSchedulerCodecRegistry | None = None,
        loss_codecs: TorchLossCodecRegistry | None = None,
        dataset_codecs: TorchDatasetCodecRegistry | None = None,
    ) -> Any:
        """Spawn a multi-process DDP run from ``export_execution_spec()``.

        Prefer this (or external ``torchrun`` with ``init_method="env://"``)
        over calling ``.run()`` with ``world_size>1`` and no launcher — the
        single-process path soft-falls back unless ``strict_distributed=True``.
        """
        from .distributed import run_distributed_spec

        return run_distributed_spec(
            self.export_execution_spec(
                agent_codecs=agent_codecs,
                model_codecs=model_codecs,
                optimizer_codecs=optimizer_codecs,
                scheduler_codecs=scheduler_codecs,
                loss_codecs=loss_codecs,
                dataset_codecs=dataset_codecs,
            ),
            timeout_seconds=timeout_seconds,
            aggregation_config=aggregation_config,
            agent_codecs=agent_codecs,
            model_codecs=model_codecs,
            optimizer_codecs=optimizer_codecs,
            scheduler_codecs=scheduler_codecs,
            loss_codecs=loss_codecs,
            dataset_codecs=dataset_codecs,
        )

    def _extract_model_init_kwargs(self, model: nn.Module) -> dict[str, Any]:
        """Extract model init kwargs using ArchitectureResolver."""
        from ..architecture_resolver import ArchitectureResolver
        return ArchitectureResolver.extract_model_kwargs(model)

    def _extract_loss_init_kwargs(self, loss_fn: nn.Module) -> dict[str, Any]:
        """Extract loss init kwargs using ArchitectureResolver."""
        from ..architecture_resolver import ArchitectureResolver
        return ArchitectureResolver.extract_loss_kwargs(loss_fn)

    def _extract_model_spec(
        self,
        model: nn.Module,
        *,
        model_codecs: TorchModelCodecRegistry | None = None,
    ) -> TorchModelSpec:
        from ..architecture_resolver import MODEL_EXTRACTORS

        codec = model_codecs.codec_for_model(model) if model_codecs is not None else None
        if codec is not None:
            return TorchModelSpec(
                module_type=qualified_model_type(type(model)),
                init_kwargs=model_codec_config(codec, model),
                state_dict={
                    name: _serialize_torch_value(tensor)
                    for name, tensor in model.state_dict().items()
                },
                codec_id=codec.codec_id,
            )
        module_type = (
            model.__class__.__name__
            if type(model) in MODEL_EXTRACTORS
            else qualified_model_type(type(model))
        )
        return TorchModelSpec(
            module_type=module_type,
            init_kwargs=self._extract_model_init_kwargs(model),
            children=[self._extract_model_spec(child, model_codecs=model_codecs) for child in model.children()],
            state_dict={
                name: _serialize_torch_value(tensor)
                for name, tensor in model.state_dict().items()
            },
        )

    @property
    def torch_adapter(self) -> TorchRuntimeAdapter:
        if self._torch_adapter is None:
            raise ValueError("Torch adapter is unavailable before `.torch(...)` is configured.")
        return self._torch_adapter

    def run(self, *, agent_coordinator: RuntimeAgentCoordinator | None = None) -> Any:
        if self.step_fn is None:
            adapter = self._torch_adapter
            if adapter is None:
                raise ValueError("TorchExperiment requires `.torch(...)` or `.runtime(step_fn=...)` before run().")

            def torch_step(ctx: RuntimeContext) -> dict[str, Any]:
                optimizer_node = ctx.graph.get("optimizer")
                learning_rate = optimizer_node.config.get("learning_rate")
                groups = adapter.components.optimizer.param_groups
                if learning_rate is not None and float(learning_rate) != float(groups[0]["lr"]):
                    set_group_learning_rates(groups, float(learning_rate))
                outputs = adapter.step(ctx)
                ctx.graph.mutate_node(
                    "optimizer",
                    learning_rate=normalize_learning_rate(adapter.components.optimizer.param_groups[0]["lr"]),
                    scheduler=adapter.scheduler_name(),
                )
                return outputs

            self.step_fn = torch_step
        if self.step_fn is None:
            raise ValueError("Torch step function was not configured.")

        # Keep TorchExperiment on the same Runtime construction / resume path as
        # Experiment.run so `.resume()` continues steps and restores weights.
        from ..memory.checkpoint import build_checkpoint_manager, build_memory_storage

        coordinator = agent_coordinator if agent_coordinator is not None else RuntimeAgentCoordinator()
        plan_bundle = self.plan_agents(agent_coordinator=coordinator)
        experiment_dir = self.artifact_dir / self.name
        storage_backend = self.storage_config.create_backend() if self.storage_config is not None else None

        checkpoint_manager = None
        if self.enable_checkpoints:
            checkpoint_manager = build_checkpoint_manager(
                experiment_dir / "checkpoints",
                storage=storage_backend,
                storage_namespace=self.name if storage_backend is not None else "",
            )

        memory = None
        if self.enable_memory:
            memory = build_memory_storage(
                experiment_dir / "memory" / "records.jsonl",
                storage=storage_backend,
                async_writes=storage_backend is None,
            )

        runtime = Runtime(
            step_fn=self.step_fn,
            graph=self.graph,
            goal=self.goal_config,
            agents=self.agents,
            event_log=EventLog(config=self.event_log_config),
            experiment_name=self.name,
            checkpoint_manager=checkpoint_manager,
            memory=memory,
            supervisor=self.supervisor_policy,
            backend=self.torch_adapter,
            agent_plan=plan_bundle.to_dict(),
            agent_coordinator=coordinator,
            artifact_dir=experiment_dir,
            intervention_policy=self.intervention_policy,
            async_agent_config=self.async_agent_config,
            rollback_policy=self.rollback_policy,
            rsi_safety_guard=self.rsi_safety_guard,
            state_history_config=self.state_history_config,
            callbacks=self.callback_list,
        )

        if self.resume_config is not None and self.resume_config.enabled and checkpoint_manager is not None:
            resume_step = self.resume_config.latest_step_from(checkpoint_manager)
            if resume_step is not None:
                checkpoint_data = checkpoint_manager.load_step(resume_step)
                if checkpoint_data is not None:
                    if checkpoint_data.get("experiment", self.name) != self.name:
                        raise ValueError("Resume failed: checkpoint experiment does not match the target experiment")
                    self._restore_state(runtime, checkpoint_data)
                    if self.resume_config.prune_old:
                        checkpoint_manager.prune_keep_last(self.resume_config.keep_checkpoints)
                else:
                    raise ValueError(
                        f"Resume failed: checkpoint for step {resume_step} could not be loaded "
                        f"from {checkpoint_manager.directory}."
                    )

        return runtime.run(agents=self.agents)
