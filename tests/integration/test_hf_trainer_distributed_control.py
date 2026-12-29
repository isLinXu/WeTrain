"""Real two-rank HF Trainer control verification over CPU Gloo."""

from __future__ import annotations

import inspect
import os
import time
from collections.abc import Mapping
from copy import deepcopy
from datetime import timedelta
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
import torch.distributed as dist
import torch.multiprocessing as mp

from wetrain import AgentDecision, BaseAgent, Experiment, InterventionPolicy, WorkUnit
from wetrain.integrations import HoldLRScheduler, build_hf_trainer_callback
from wetrain.testing import (
    BackendStopEvidence,
    BackendTrainingEvidence,
    assert_backend_stop_contract,
    assert_backend_update_contract,
)

pytestmark = [pytest.mark.integration, pytest.mark.torch]


def _spawn_bounded(worker, args) -> None:
    context = mp.spawn(worker, args=args, nprocs=2, join=False)
    try:
        deadline = time.monotonic() + 120
        while not context.join(timeout=1):
            if time.monotonic() > deadline:
                pytest.fail("HF Trainer Gloo workers did not finish within 120 seconds")
    finally:
        for process in context.processes:
            if process.is_alive():
                process.terminate()
            process.join(timeout=5)


def _equal_rank_mean_metric_reducer(rank_metrics):
    names = set(rank_metrics[0])
    if any(set(values) != names for values in rank_metrics[1:]):
        raise ValueError("HF ranks reported different metric names")
    return {
        name: sum(float(values[name]) for values in rank_metrics) / len(rank_metrics)
        for name in sorted(names)
    }


def _patch_accelerate_dataloader_compatibility() -> None:
    from torch.utils.data import DataLoader

    # Accelerate's torch-version check treats this environment's vendor
    # suffix (2.5.1+cu124) as >= 2.6 and passes a DataLoader kwarg that this
    # installed PyTorch does not support.
    if "in_order" not in inspect.signature(DataLoader).parameters:
        import accelerate.data_loader

        accelerate.data_loader._PYTORCH_DATALOADER_KWARGS.pop("in_order", None)


def _hf_trainer_worker(rank: int, directory: str, mode: str, initial_lr: float, controlled_lr: float) -> None:
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    os.environ.update(
        {
            "RANK": str(rank),
            "WORLD_SIZE": "2",
            "LOCAL_RANK": str(rank),
            "LOCAL_WORLD_SIZE": "2",
            "MASTER_ADDR": "127.0.0.1",
            "MASTER_PORT": "29683",
        }
    )
    dist.init_process_group(
        "gloo",
        init_method=f"file://{root / 'init'}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=90),
    )
    try:
        from torch import nn
        from torch.utils.data import Dataset
        from transformers import Trainer, TrainerCallback, TrainingArguments

        _patch_accelerate_dataloader_compatibility()

        class _Dataset(Dataset):
            def __len__(self) -> int:
                return 12

            def __getitem__(self, index: int):
                features = torch.tensor([float(index) / 11.0, float(index % 4) / 3.0])
                return {"features": features, "labels": torch.tensor(index % 2, dtype=torch.long)}

        class _Model(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.classifier = nn.Linear(2, 2)

            def forward(self, features, labels=None):
                logits = self.classifier(features)
                loss = nn.functional.cross_entropy(logits, labels) if labels is not None else None
                return {"loss": loss, "logits": logits}

        class _OneStepLR(BaseAgent):
            name = "hf-ddp-one-step-lr"

            def decide(self, graph, state):
                if state.step == 1:
                    return AgentDecision(
                        "adjust_learning_rate",
                        "verify the next distributed HF Trainer update",
                        {"learning_rate": controlled_lr},
                    )
                return None

            def apply(self, graph, mutations, decision):
                mutations.set_learning_rate(decision.payload["learning_rate"])

        class _ManualNativeLR(TrainerCallback):
            def __init__(self, optimizer) -> None:
                self.optimizer = optimizer

            def on_log(self, args, state, control, logs=None, **kwargs):
                if int(getattr(state, "global_step", 0)) == 1:
                    for group in self.optimizer.param_groups:
                        group["lr"] = controlled_lr
                return control

        torch.manual_seed(439)
        model = _Model()
        optimizer = torch.optim.SGD(model.parameters(), lr=initial_lr)
        consumed_lrs: list[float] = []
        losses: list[float] = []
        pending_local_samples = 0

        def _record_forward(_module, _inputs, kwargs) -> None:
            nonlocal pending_local_samples
            consumed_lrs.append(float(optimizer.param_groups[0]["lr"]))
            features = kwargs.get("features")
            if torch.is_tensor(features):
                pending_local_samples += int(features.shape[0])

        model.register_forward_pre_hook(_record_forward, with_kwargs=True)

        def _record_loss(_module, _inputs, output) -> None:
            if isinstance(output, dict) and torch.is_tensor(output.get("loss")):
                losses.append(float(output["loss"].detach().cpu()))

        model.register_forward_hook(_record_loss)
        callbacks = []
        callback = None
        experiment = None
        if mode in {"observe", "agent"}:
            experiment = (
                Experiment(f"hf-ddp-{mode}-rank-{rank}")
                .artifacts(root / f"artifacts-rank-{rank}")
                .optimizer("sgd", learning_rate=initial_lr)
                .goal(primary_metric="loss", direction="min", max_steps=3)
                .interventions(InterventionPolicy.learning_rate(max_calls=1, cooldown_steps=0))
            )
            if mode == "agent":
                experiment.agent(_OneStepLR())

            def _extract_local_samples(_context):
                nonlocal pending_local_samples
                count = pending_local_samples
                pending_local_samples = 0
                return WorkUnit(
                    count=count,
                    name="samples",
                    scope="rank_local",
                )

            callback = build_hf_trainer_callback(
                experiment.bridge(),
                optimizer=optimizer,
                log_every=1,
                work_unit_extractor=_extract_local_samples,
                distributed_metric_reducer=_equal_rank_mean_metric_reducer,
                distributed_metric_reducer_id="hf-ddp-test-equal-rank-mean-v1",
            )
            callbacks.append(callback)
        elif mode == "native_controlled":
            callbacks.append(_ManualNativeLR(optimizer))

        args = TrainingArguments(
            output_dir=str(root / f"hf-output-rank-{rank}"),
            max_steps=3,
            per_device_train_batch_size=1,
            logging_strategy="steps",
            logging_steps=1,
            learning_rate=initial_lr,
            lr_scheduler_type="constant",
            report_to=[],
            save_strategy="no",
            remove_unused_columns=False,
            use_cpu=True,
            ddp_backend="gloo",
            seed=439,
            data_seed=439,
            disable_tqdm=True,
        )
        trainer = Trainer(
            model=model,
            args=args,
            train_dataset=_Dataset(),
            callbacks=callbacks,
            optimizers=(optimizer, HoldLRScheduler(optimizer)),
        )
        trainer.train()

        bridge = callback.adapter.bridge if callback is not None else None
        experiment_agents = experiment.agents if experiment is not None else []
        record = {
            "model_state": {name: value.detach().cpu().clone() for name, value in trainer.model.state_dict().items()},
            "optimizer_state": deepcopy(optimizer.state_dict()),
            "losses": losses,
            "consumed_lrs": consumed_lrs,
            "updates": len(consumed_lrs),
            "ddp_wrapped": isinstance(trainer.model_wrapped, torch.nn.parallel.DistributedDataParallel),
            "interventions": bridge.intervention_tracker.to_dict() if bridge is not None else {},
            "agent_state": [agent.checkpoint_state() for agent in experiment_agents],
            "work_units": bridge.state.history.get("data.work_units", []) if bridge is not None else [],
            "work_unit_scopes": (
                bridge.state.categorical_history.get("data.work_unit_scope", [])
                if bridge is not None
                else []
            ),
        }
        torch.save(record, root / f"rank-{rank}.pt")
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="Gloo unavailable")
def test_real_hf_trainer_gloo_lr_control_matches_native_reference(tmp_path: Path) -> None:
    """Check real HF DDP updates, callback collectives and rank agreement on CPU."""
    pytest.importorskip("transformers")
    pytest.importorskip("accelerate")

    initial_lr = 0.08
    controlled_lr = 0.025

    probe_optimizer = torch.optim.SGD(torch.nn.Linear(1, 1).parameters(), lr=initial_lr)
    probe = (
        Experiment("hf-ddp-contract-probe")
        .artifacts(tmp_path / "contract-probe")
        .optimizer("sgd", learning_rate=initial_lr)
        .goal(primary_metric="loss", direction="min", max_steps=3)
        .interventions(InterventionPolicy.learning_rate(max_calls=1, cooldown_steps=0))
        .foreign_adapter(optimizer=probe_optimizer)
    )
    capabilities = probe.capabilities()
    probe.finish()

    runs = {}

    def _scenario(mode: str):
        def _run() -> BackendTrainingEvidence:
            root = tmp_path / mode
            root.mkdir(parents=True, exist_ok=True)
            _spawn_bounded(_hf_trainer_worker, (str(root), mode, initial_lr, controlled_lr))
            rank_records = {
                rank: torch.load(root / f"rank-{rank}.pt", map_location="cpu", weights_only=False)
                for rank in range(2)
            }
            assert all(record["ddp_wrapped"] for record in rank_records.values())
            runs[mode] = rank_records
            updates = {record["updates"] for record in rank_records.values()}
            assert updates == {3}
            return BackendTrainingEvidence(
                model_state={rank: record["model_state"] for rank, record in rank_records.items()},
                optimizer_state={rank: record["optimizer_state"] for rank, record in rank_records.items()},
                trajectory={rank: record["losses"] for rank, record in rank_records.items()},
                updates=updates.pop(),
                controls={
                    "adjust_learning_rate": {
                        rank: record["consumed_lrs"] for rank, record in rank_records.items()
                    }
                },
            )

        return _run

    def _values_equal(left, right) -> bool:
        if torch.is_tensor(left) and torch.is_tensor(right):
            return bool(torch.allclose(left, right, rtol=1e-6, atol=1e-7))
        if isinstance(left, Mapping) and isinstance(right, Mapping):
            return left.keys() == right.keys() and all(_values_equal(left[key], right[key]) for key in left)
        if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
            return len(left) == len(right) and all(
                _values_equal(a, b) for a, b in zip(left, right, strict=True)
            )
        if isinstance(left, float) and isinstance(right, float):
            return abs(left - right) <= 1e-8
        return left == right

    expected_control = {rank: [initial_lr, controlled_lr, controlled_lr] for rank in range(2)}
    assert_backend_update_contract(
        capabilities,
        action="adjust_learning_rate",
        expected_control=expected_control,
        native_baseline=_scenario("baseline"),
        observe_only=_scenario("observe"),
        native_reference=_scenario("native_controlled"),
        agent_controlled=_scenario("agent"),
        values_equal=_values_equal,
    )

    agent_runs = runs["agent"]
    assert agent_runs[0]["interventions"]["counts"] == {"adjust_learning_rate": 1}
    assert agent_runs[0]["interventions"] == agent_runs[1]["interventions"]
    assert agent_runs[0]["agent_state"] == agent_runs[1]["agent_state"]
    expected_work = [(1, 2.0), (2, 2.0), (3, 2.0)]
    expected_scope = [(1, "global"), (2, "global"), (3, "global")]
    for mode in ("observe", "agent"):
        assert runs[mode][0]["work_units"] == expected_work
        assert runs[mode][1]["work_units"] == expected_work
        assert runs[mode][0]["work_unit_scopes"] == expected_scope
        assert runs[mode][1]["work_unit_scopes"] == expected_scope


def _hf_trainer_stop_worker(rank: int, directory: str, mode: str, stop_step: int) -> None:
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    os.environ.update(
        {
            "RANK": str(rank),
            "WORLD_SIZE": "2",
            "LOCAL_RANK": str(rank),
            "LOCAL_WORLD_SIZE": "2",
            "MASTER_ADDR": "127.0.0.1",
            "MASTER_PORT": "29683",
        }
    )
    dist.init_process_group(
        "gloo",
        init_method=f"file://{root / 'init'}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=90),
    )
    try:
        from torch import nn
        from torch.utils.data import Dataset
        from transformers import Trainer, TrainerCallback, TrainingArguments

        _patch_accelerate_dataloader_compatibility()

        initial_lr = 0.08
        max_steps = 6

        class _Dataset(Dataset):
            def __len__(self) -> int:
                return 12

            def __getitem__(self, index: int):
                features = torch.tensor([float(index) / 11.0, float(index % 4) / 3.0])
                return {"features": features, "labels": torch.tensor(index % 2, dtype=torch.long)}

        class _Model(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.classifier = nn.Linear(2, 2)

            def forward(self, features, labels=None):
                logits = self.classifier(features)
                loss = nn.functional.cross_entropy(logits, labels) if labels is not None else None
                return {"loss": loss, "logits": logits}

        class _StopAtStepAgent(BaseAgent):
            name = "hf-ddp-stop-at-native-step-agent"

            def decide(self, graph, state):
                if state.step == stop_step:
                    return AgentDecision("stop_training", "stop all ranks at the configured native update")
                return None

            def apply(self, graph, mutations, decision):
                mutations.request_stop(decision.reason, status="max_steps_reached")

        class _NativeStopAtStep(TrainerCallback):
            def on_log(self, args, state, control, logs=None, **kwargs):
                if int(state.global_step) == stop_step:
                    control.should_training_stop = True
                return control

        class _ObserveStopSignal(TrainerCallback):
            def __init__(self) -> None:
                self.signal_steps: list[int] = []

            def on_log(self, args, state, control, logs=None, **kwargs):
                step = int(state.global_step)
                if control.should_training_stop and (not self.signal_steps or self.signal_steps[-1] != step):
                    self.signal_steps.append(step)
                return control

        torch.manual_seed(947)
        model = _Model()
        optimizer = torch.optim.SGD(model.parameters(), lr=initial_lr, momentum=0.9)
        consumed_lrs: list[float] = []
        losses: list[float] = []
        model.register_forward_pre_hook(
            lambda _module, _inputs: consumed_lrs.append(float(optimizer.param_groups[0]["lr"]))
        )

        def _record_loss(_module, _inputs, output) -> None:
            if isinstance(output, dict) and torch.is_tensor(output.get("loss")):
                losses.append(float(output["loss"].detach().cpu()))

        model.register_forward_hook(_record_loss)
        callbacks = []
        callback = None
        if mode == "agent":
            experiment = (
                Experiment(f"hf-ddp-stop-rank-{rank}")
                .artifacts(root / f"artifacts-rank-{rank}")
                .optimizer("sgd", learning_rate=initial_lr)
                .goal(primary_metric="loss", direction="min", max_steps=max_steps)
                .agent(_StopAtStepAgent())
            )
            callback = build_hf_trainer_callback(
                experiment.bridge(),
                optimizer=optimizer,
                log_every=1,
                distributed_metric_reducer=_equal_rank_mean_metric_reducer,
                distributed_metric_reducer_id="hf-ddp-test-equal-rank-mean-v1",
            )
            callbacks.append(callback)
        elif mode == "native":
            callbacks.append(_NativeStopAtStep())
        else:
            raise ValueError(f"unsupported HF stop test mode: {mode}")
        observer = _ObserveStopSignal()
        callbacks.append(observer)

        args = TrainingArguments(
            output_dir=str(root / f"hf-output-{mode}-rank-{rank}"),
            max_steps=max_steps,
            per_device_train_batch_size=1,
            logging_strategy="steps",
            logging_steps=1,
            learning_rate=initial_lr,
            lr_scheduler_type="constant",
            report_to=[],
            save_strategy="no",
            remove_unused_columns=False,
            use_cpu=True,
            ddp_backend="gloo",
            seed=947,
            data_seed=947,
            disable_tqdm=True,
        )
        trainer = Trainer(
            model=model,
            args=args,
            train_dataset=_Dataset(),
            callbacks=callbacks,
            optimizers=(optimizer, HoldLRScheduler(optimizer)),
        )
        trainer.train()
        if callback is not None:
            assert callback.last_result is not None and callback.last_result.should_stop

        record = {
            "model_state": {
                name: value.detach().cpu().clone() for name, value in trainer.model.state_dict().items()
            },
            "optimizer_state": deepcopy(optimizer.state_dict()),
            "losses": losses,
            "consumed_lrs": consumed_lrs,
            "updates": int(trainer.state.global_step),
            "stop_signal_steps": list(observer.signal_steps),
            "ddp_wrapped": isinstance(trainer.model_wrapped, torch.nn.parallel.DistributedDataParallel),
        }
        torch.save(record, root / f"rank-{rank}.pt")
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="Gloo unavailable")
def test_real_hf_trainer_gloo_agent_stop_matches_native_reference(tmp_path: Path) -> None:
    """Require Agent stop propagation and native update agreement on both HF DDP ranks."""
    pytest.importorskip("transformers")
    pytest.importorskip("accelerate")

    initial_lr = 0.08
    stop_step = 3
    max_steps = 6
    probe_optimizer = torch.optim.SGD(torch.nn.Linear(1, 1).parameters(), lr=initial_lr, momentum=0.9)
    probe_adapter = (
        Experiment("hf-ddp-stop-contract-probe")
        .optimizer("sgd", learning_rate=initial_lr)
        .goal(primary_metric="loss", direction="min", max_steps=max_steps)
        .foreign_adapter(optimizer=probe_optimizer)
    )
    capabilities = probe_adapter.capabilities()
    probe_adapter.finish(status="stopped")

    runs = {}

    def _values_equal(left, right) -> bool:
        if torch.is_tensor(left) and torch.is_tensor(right):
            return bool(torch.allclose(left, right, rtol=1e-6, atol=1e-7))
        if isinstance(left, Mapping) and isinstance(right, Mapping):
            return left.keys() == right.keys() and all(_values_equal(left[key], right[key]) for key in left)
        if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
            return len(left) == len(right) and all(
                _values_equal(a, b) for a, b in zip(left, right, strict=True)
            )
        if isinstance(left, float) and isinstance(right, float):
            return abs(left - right) <= 1e-8
        return left == right

    def _scenario(mode: str):
        def _run() -> BackendStopEvidence:
            root = tmp_path / mode
            root.mkdir(parents=True, exist_ok=True)
            _spawn_bounded(_hf_trainer_stop_worker, (str(root), mode, stop_step))
            rank_records = {
                rank: torch.load(root / f"rank-{rank}.pt", map_location="cpu", weights_only=False)
                for rank in range(2)
            }
            assert all(record["ddp_wrapped"] for record in rank_records.values())
            assert {tuple(record["stop_signal_steps"]) for record in rank_records.values()} == {(stop_step,)}
            updates = {record["updates"] for record in rank_records.values()}
            assert updates == {stop_step}
            runs[mode] = rank_records
            training = BackendTrainingEvidence(
                model_state={rank: record["model_state"] for rank, record in rank_records.items()},
                optimizer_state={rank: record["optimizer_state"] for rank, record in rank_records.items()},
                trajectory={rank: record["losses"] for rank, record in rank_records.items()},
                updates=updates.pop(),
                controls={
                    "learning_rate": {rank: record["consumed_lrs"] for rank, record in rank_records.items()}
                },
            )
            return BackendStopEvidence(training, stop_signal_steps=(stop_step,))

        return _run

    assert_backend_stop_contract(
        capabilities,
        expected_stop_step=stop_step,
        native_reference=_scenario("native"),
        agent_controlled=_scenario("agent"),
        values_equal=_values_equal,
    )
    assert _values_equal(runs["agent"][0]["model_state"], runs["agent"][1]["model_state"])
    assert _values_equal(runs["agent"][0]["optimizer_state"], runs["agent"][1]["optimizer_state"])


def _hf_trainer_resume_worker(rank: int, directory: str, phase: str) -> None:
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    os.environ.update(
        {
            "RANK": str(rank),
            "WORLD_SIZE": "2",
            "LOCAL_RANK": str(rank),
            "LOCAL_WORLD_SIZE": "2",
            "MASTER_ADDR": "127.0.0.1",
            "MASTER_PORT": "29683",
        }
    )
    dist.init_process_group(
        "gloo",
        init_method=f"file://{root / f'init-{phase}'}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=90),
    )
    try:
        from torch import nn
        from torch.utils.data import Dataset
        from transformers import Trainer, TrainerCallback, TrainingArguments

        _patch_accelerate_dataloader_compatibility()

        device_getter = TrainingArguments.device.fget
        assert device_getter is not None

        # Transformers uses this device as torch.load's map_location. CPU
        # training has no rank-local device index, even under Gloo DDP.
        def _unindexed_cpu_device(args):
            device = device_getter(args)
            return torch.device("cpu") if device.type == "cpu" else device

        TrainingArguments.device = property(_unindexed_cpu_device)

        initial_lr = 0.08
        controlled_lr = 0.025
        max_steps = 4

        class _Dataset(Dataset):
            def __len__(self) -> int:
                return 12

            def __getitem__(self, index: int):
                features = torch.tensor([float(index) / 11.0, float(index % 4) / 3.0])
                return {"features": features, "labels": torch.tensor(index % 2, dtype=torch.long)}

        class _Model(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.classifier = nn.Linear(2, 2)
                self.seen_indices: list[int] = []

            def forward(self, features, labels=None):
                self.seen_indices.extend(
                    int(round(float(value) * 11.0)) for value in features[:, 0].detach().cpu()
                )
                logits = self.classifier(features)
                loss = nn.functional.cross_entropy(logits, labels) if labels is not None else None
                return {"loss": loss, "logits": logits}

        class _ResumeAgent(BaseAgent):
            name = "hf-ddp-resume-agent"

            def __init__(self) -> None:
                self.triggered = False
                self.observed_steps: list[int] = []
                self._set_checkpoint_config({"trigger_step": 3, "learning_rate": controlled_lr})

            def observe(self, state) -> None:
                if not self.observed_steps or self.observed_steps[-1] != state.step:
                    self.observed_steps.append(state.step)

            def decide(self, graph, state):
                if state.step == 3 and not self.triggered:
                    return AgentDecision(
                        "adjust_learning_rate",
                        "verify the next optimizer update after distributed resume",
                        {"learning_rate": controlled_lr},
                    )
                return None

            def apply(self, graph, mutations, decision) -> None:
                mutations.set_learning_rate(decision.payload["learning_rate"])
                self.triggered = True

            def checkpoint_state(self) -> dict[str, object]:
                return {"triggered": self.triggered, "observed_steps": list(self.observed_steps)}

            def validate_checkpoint_state(self, state) -> None:
                if (
                    not isinstance(state, dict)
                    or type(state.get("triggered")) is not bool
                    or not isinstance(state.get("observed_steps"), list)
                    or any(type(step) is not int or step < 0 for step in state["observed_steps"])
                ):
                    raise ValueError("invalid distributed HF resume-agent state")

            def load_checkpoint_state(self, state) -> None:
                self.validate_checkpoint_state(state)
                self.triggered = state["triggered"]
                self.observed_steps = list(state["observed_steps"])

        class _StopAtStep(TrainerCallback):
            def on_step_end(self, args, state, control, **kwargs):
                if int(state.global_step) == 2:
                    control.should_training_stop = True
                return control

        torch.manual_seed(431)
        model = _Model()
        optimizer = torch.optim.SGD(model.parameters(), lr=initial_lr, momentum=0.9)
        consumed_lrs: list[float] = []
        losses: list[float] = []
        model.register_forward_pre_hook(
            lambda _module, _inputs: consumed_lrs.append(float(optimizer.param_groups[0]["lr"]))
        )

        def _record_loss(_module, _inputs, output) -> None:
            if isinstance(output, dict) and torch.is_tensor(output.get("loss")):
                losses.append(float(output["loss"].detach().cpu()))

        model.register_forward_hook(_record_loss)
        agent = _ResumeAgent()
        experiment = (
            Experiment("hf-ddp-joint-resume")
            .artifacts(root / "artifacts")
            .optimizer("sgd", learning_rate=initial_lr)
            .goal(primary_metric="loss", direction="min", max_steps=max_steps)
            .interventions(
                InterventionPolicy.learning_rate(
                    max_calls=1,
                    cooldown_steps=0,
                    min_lr=1e-5,
                    max_lr=0.2,
                )
            )
            .agent(agent)
        )
        callback = build_hf_trainer_callback(
            experiment.bridge(),
            optimizer=optimizer,
            log_every=1,
            distributed_metric_reducer=_equal_rank_mean_metric_reducer,
            distributed_metric_reducer_id="hf-ddp-test-equal-rank-mean-v1",
        )
        args = TrainingArguments(
            output_dir=str(root / "hf-output"),
            max_steps=max_steps,
            per_device_train_batch_size=1,
            logging_strategy="steps",
            logging_steps=1,
            save_strategy="steps",
            save_steps=2,
            learning_rate=initial_lr,
            lr_scheduler_type="constant",
            report_to=[],
            remove_unused_columns=False,
            use_cpu=True,
            ddp_backend="gloo",
            seed=431,
            data_seed=431,
            disable_tqdm=True,
        )
        callbacks = [callback, *([_StopAtStep()] if phase == "start" else [])]
        train_dataset = _Dataset()
        trainer = Trainer(
            model=model,
            args=args,
            train_dataset=train_dataset,
            callbacks=callbacks,
            optimizers=(optimizer, HoldLRScheduler(optimizer)),
        )
        if phase == "resume":
            trainer.train(resume_from_checkpoint=str(root / "hf-output" / "checkpoint-2"))
        else:
            trainer.train()
        assert isinstance(trainer.model_wrapped, torch.nn.parallel.DistributedDataParallel)

        manager = callback.adapter.bridge.checkpoint_manager
        record = {
            "model_state": {
                name: value.detach().cpu().clone() for name, value in trainer.model.state_dict().items()
            },
            "optimizer_state": deepcopy(optimizer.state_dict()),
            "losses": losses,
            "sample_indices": list(model.seen_indices),
            "consumed_lrs": consumed_lrs,
            "global_step": int(trainer.state.global_step),
            "bridge_step": callback.adapter.bridge.state.step,
            "ddp_wrapped": isinstance(
                trainer.model_wrapped, torch.nn.parallel.DistributedDataParallel
            ),
            "interventions": callback.adapter.bridge.intervention_tracker.to_dict(),
            "agent_state": agent.checkpoint_state(),
            "checkpoint_steps": manager.list_steps() if manager is not None else [],
        }
        torch.save(record, root / f"{phase}-rank-{rank}.pt")
    finally:
        dist.destroy_process_group()


def _assert_tree_close(expected, actual) -> None:
    if torch.is_tensor(expected):
        assert torch.is_tensor(actual)
        torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-7)
    elif isinstance(expected, Mapping):
        assert isinstance(actual, Mapping)
        assert actual.keys() == expected.keys()
        for key in expected:
            _assert_tree_close(expected[key], actual[key])
    elif isinstance(expected, (list, tuple)):
        assert isinstance(actual, (list, tuple))
        assert len(actual) == len(expected)
        for expected_item, actual_item in zip(expected, actual, strict=True):
            _assert_tree_close(expected_item, actual_item)
    elif isinstance(expected, float):
        assert actual == pytest.approx(expected, rel=1e-8, abs=1e-8)
    else:
        assert actual == expected


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="Gloo unavailable")
def test_real_hf_trainer_gloo_resume_matches_uninterrupted_run(tmp_path: Path) -> None:
    """Resume a real two-rank Trainer checkpoint with its exact WeTrain sidecar."""
    pytest.importorskip("transformers")
    pytest.importorskip("accelerate")
    from wetrain.memory.checkpoint import CheckpointManager

    baseline_root = tmp_path / "uninterrupted"
    resumed_root = tmp_path / "resumed"
    _spawn_bounded(_hf_trainer_resume_worker, (str(baseline_root), "uninterrupted"))
    baseline = {
        rank: torch.load(baseline_root / f"uninterrupted-rank-{rank}.pt", map_location="cpu", weights_only=False)
        for rank in range(2)
    }

    _spawn_bounded(_hf_trainer_resume_worker, (str(resumed_root), "start"))
    stopped = {
        rank: torch.load(resumed_root / f"start-rank-{rank}.pt", map_location="cpu", weights_only=False)
        for rank in range(2)
    }
    native_checkpoint = resumed_root / "hf-output" / "checkpoint-2"
    assert native_checkpoint.is_dir()
    sidecars = CheckpointManager(
        resumed_root / "artifacts" / "hf-ddp-joint-resume" / "checkpoints"
    )
    sidecar = sidecars.load_step(2)
    assert sidecar is not None
    assert sidecar["state"]["step"] == 2
    assert sidecar["agent_state"]["entries"][0]["state"] == {
        "triggered": False,
        "observed_steps": [1, 2],
    }

    _spawn_bounded(_hf_trainer_resume_worker, (str(resumed_root), "resume"))
    resumed = {
        rank: torch.load(resumed_root / f"resume-rank-{rank}.pt", map_location="cpu", weights_only=False)
        for rank in range(2)
    }
    assert sidecars.list_steps() == [2, 4]

    for rank in range(2):
        assert baseline[rank]["ddp_wrapped"]
        assert stopped[rank]["ddp_wrapped"]
        assert resumed[rank]["ddp_wrapped"]
        assert baseline[rank]["global_step"] == resumed[rank]["global_step"] == 4
        assert stopped[rank]["global_step"] == stopped[rank]["bridge_step"] == 2
        assert resumed[rank]["bridge_step"] == 4
        assert baseline[rank]["consumed_lrs"] == (
            stopped[rank]["consumed_lrs"] + resumed[rank]["consumed_lrs"]
        ) == [0.08, 0.08, 0.08, 0.025]
        assert baseline[rank]["losses"] == pytest.approx(
            stopped[rank]["losses"] + resumed[rank]["losses"], rel=1e-7, abs=1e-8
        )
        assert baseline[rank]["sample_indices"] == (
            stopped[rank]["sample_indices"] + resumed[rank]["sample_indices"]
        )
        _assert_tree_close(baseline[rank]["model_state"], resumed[rank]["model_state"])
        _assert_tree_close(baseline[rank]["optimizer_state"], resumed[rank]["optimizer_state"])
        assert baseline[rank]["agent_state"] == resumed[rank]["agent_state"]
        assert resumed[rank]["agent_state"] == {
            "triggered": True,
            "observed_steps": [1, 2, 3, 4],
        }
        assert baseline[rank]["interventions"] == resumed[rank]["interventions"]
        assert resumed[rank]["interventions"]["counts"] == {"adjust_learning_rate": 1}

    for field in ("model_state", "optimizer_state", "agent_state", "interventions"):
        _assert_tree_close(resumed[0][field], resumed[1][field])
