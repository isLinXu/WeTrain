"""Native-update comparisons for a real PyTorch Lightning Trainer."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from math import isclose
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pl = pytest.importorskip("pytorch_lightning")
from torch import nn
from torch.utils.data import DataLoader, Dataset

from wetrain import AgentDecision, BaseAgent, Experiment, InterventionPolicy, RecoveryAgent, build_lightning_callback
from wetrain.testing import (
    BackendRecoveryEvidence,
    BackendStopEvidence,
    BackendTrainingEvidence,
    assert_backend_recovery_contract,
    assert_backend_stop_contract,
    assert_backend_update_contract,
)

pytestmark = [pytest.mark.integration, pytest.mark.torch]

INITIAL_LR = 0.08
CONTROLLED_LR = 0.025
STEPS = 3


class _FixedClassificationData(Dataset):
    def __len__(self) -> int:
        return 6

    def __getitem__(self, index: int):
        features = torch.tensor([float(index) / 5.0, float(index % 3) / 2.0])
        return features, torch.tensor(index % 2, dtype=torch.long)


class _OneStepLR(BaseAgent):
    name = "lightning-native-update-reference"

    def decide(self, graph, state):
        if state.step == 1:
            return AgentDecision(
                "adjust_learning_rate",
                "verify the next Lightning optimizer update",
                {"learning_rate": CONTROLLED_LR},
            )
        return None

    def apply(self, graph, mutations, decision):
        mutations.set_learning_rate(decision.payload["learning_rate"])


class _Classifier(pl.LightningModule):
    def __init__(self, mode: str, artifact_root: Path) -> None:
        super().__init__()
        self.network = nn.Linear(2, 2)
        self.mode = mode
        self.used_lrs: list[float] = []
        self.training_losses: list[float] = []
        self._last_loss: float | None = None
        self._control_step = 0
        self.adapter = None
        if mode in {"observe", "agent"}:
            experiment = (
                Experiment(f"lightning-{mode}")
                .artifacts(artifact_root)
                .optimizer("sgd", learning_rate=INITIAL_LR)
                .goal(primary_metric="loss", direction="min", max_steps=STEPS)
            )
            if mode == "agent":
                experiment.interventions(
                    InterventionPolicy.learning_rate(
                        max_calls=1,
                        cooldown_steps=0,
                        min_lr=1e-5,
                        max_lr=0.2,
                    )
                ).agent(_OneStepLR())
            self.adapter = experiment.foreign_adapter()

    def training_step(self, batch, batch_idx):
        features, labels = batch
        optimizer = self.trainer.optimizers[0]
        self.used_lrs.append(float(optimizer.param_groups[0]["lr"]))
        loss = nn.functional.cross_entropy(self.network(features), labels)
        self._last_loss = float(loss.detach())
        self.training_losses.append(self._last_loss)
        return loss

    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), lr=INITIAL_LR, momentum=0.9)

    def on_train_batch_end(self, outputs, batch, batch_idx) -> None:
        self._control_step += 1
        optimizer = self.trainer.optimizers[0]
        if self.mode == "native_controlled" and self._control_step == 1:
            for group in optimizer.param_groups:
                group["lr"] = CONTROLLED_LR
        if self.adapter is None:
            return
        self.adapter.optimizer = optimizer
        assert self._last_loss is not None
        result = self.adapter.report_step(
            {"loss": self._last_loss},
            step=self._control_step,
            learning_rate=float(optimizer.param_groups[0]["lr"]),
            run_agents=self.mode == "agent",
            save_checkpoint=False,
            framework="pytorch-lightning",
        )
        if result.should_stop:
            self.trainer.should_stop = True

    def on_train_end(self) -> None:
        if self.adapter is not None:
            self.adapter.finish()


def _run(mode: str, artifact_root: Path, *, seed: int, accelerator: str = "cpu"):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    model = _Classifier(mode, artifact_root)
    trainer = pl.Trainer(
        accelerator=accelerator,
        devices=1,
        max_steps=STEPS,
        max_epochs=1,
        limit_train_batches=STEPS,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        num_sanity_val_steps=0,
        deterministic=True,
        log_every_n_steps=1,
    )
    expected_device = "cuda" if accelerator == "gpu" else "cpu"
    assert trainer.strategy.root_device.type == expected_device
    trainer.fit(
        model,
        train_dataloaders=DataLoader(_FixedClassificationData(), batch_size=2, shuffle=False),
    )
    evidence = BackendTrainingEvidence(
        model_state={name: value.detach().cpu().clone() for name, value in model.state_dict().items()},
        optimizer_state=deepcopy(trainer.optimizers[0].state_dict()),
        trajectory={"training_loss": list(model.training_losses)},
        updates=trainer.global_step,
        controls={"adjust_learning_rate": list(model.used_lrs)},
    )
    return evidence, model.used_lrs, model.adapter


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
        return isclose(left, right, rel_tol=1e-6, abs_tol=1e-7)
    return left == right


@pytest.mark.parametrize("accelerator", ["cpu", "gpu"])
def test_lightning_agent_stop_matches_native_reference(tmp_path: Path, accelerator: str) -> None:
    """Verify an Agent stop reaches the Lightning loop at the exact update on CPU/CUDA."""
    if accelerator == "gpu" and not torch.cuda.is_available():
        pytest.skip("Lightning CUDA stop check requires an available CUDA device")

    stop_step = 3
    max_steps = 6

    class _StopAtStepAgent(BaseAgent):
        name = "lightning-stop-at-native-step-agent"

        def decide(self, graph, state):
            if state.step == stop_step:
                return AgentDecision("stop_training", "stop at the configured native update")
            return None

        def apply(self, graph, mutations, decision):
            mutations.request_stop(decision.reason, status="max_steps_reached")

    class _Classifier(pl.LightningModule):
        def __init__(self) -> None:
            super().__init__()
            self.network = nn.Linear(2, 2)
            self.used_lrs: list[float] = []
            self.training_losses: list[float] = []

        def training_step(self, batch, batch_idx):
            features, labels = batch
            optimizer = self.trainer.optimizers[0]
            self.used_lrs.append(float(optimizer.param_groups[0]["lr"]))
            loss = nn.functional.cross_entropy(self.network(features), labels)
            self.training_losses.append(float(loss.detach().cpu()))
            return loss

        def configure_optimizers(self):
            return torch.optim.SGD(self.parameters(), lr=INITIAL_LR, momentum=0.9)

    class _NativeStopAtStep(pl.Callback):
        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx) -> None:
            if int(trainer.global_step) == stop_step:
                trainer.should_stop = True

    class _ObserveStopSignal(pl.Callback):
        def __init__(self) -> None:
            self.signal_steps: list[int] = []

        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx) -> None:
            step = int(trainer.global_step)
            if trainer.should_stop and (not self.signal_steps or self.signal_steps[-1] != step):
                self.signal_steps.append(step)

    probe_adapter = (
        Experiment("lightning-stop-contract-probe")
        .optimizer("sgd", learning_rate=INITIAL_LR)
        .goal(primary_metric="loss", direction="min", max_steps=max_steps)
        .foreign_adapter()
    )
    capabilities = probe_adapter.capabilities()
    probe_adapter.finish(status="stopped")

    runs = {}

    def _scenario(*, agent_controlled: bool):
        def _run() -> BackendStopEvidence:
            torch.manual_seed(1741)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(1741)
            model = _Classifier()
            callback = None
            callbacks: list[pl.Callback] = []
            if agent_controlled:
                experiment = (
                    Experiment("lightning-agent-stop-contract")
                    .artifacts(tmp_path / f"agent-{accelerator}-artifacts")
                    .optimizer("sgd", learning_rate=INITIAL_LR)
                    .goal(primary_metric="loss", direction="min", max_steps=max_steps)
                    .agent(_StopAtStepAgent())
                )
                callback = build_lightning_callback(experiment.foreign_adapter())
                assert callback.adapter.capabilities().name == "pytorch-lightning"
                callbacks.append(callback)
            else:
                callbacks.append(_NativeStopAtStep())
            observer = _ObserveStopSignal()
            callbacks.append(observer)

            trainer = pl.Trainer(
                accelerator=accelerator,
                devices=1,
                max_steps=max_steps,
                max_epochs=4,
                limit_train_batches=4,
                logger=False,
                enable_checkpointing=False,
                enable_progress_bar=False,
                enable_model_summary=False,
                num_sanity_val_steps=0,
                deterministic=True,
                callbacks=callbacks,
            )
            expected_device = "cuda" if accelerator == "gpu" else "cpu"
            assert trainer.strategy.root_device.type == expected_device
            trainer.fit(
                model,
                train_dataloaders=DataLoader(_FixedClassificationData(), batch_size=2, shuffle=False),
            )
            if callback is not None:
                assert callback.last_result is not None and callback.last_result.should_stop

            evidence = BackendTrainingEvidence(
                model_state={
                    name: value.detach().cpu().clone() for name, value in model.state_dict().items()
                },
                optimizer_state=deepcopy(trainer.optimizers[0].state_dict()),
                trajectory=list(model.training_losses),
                updates=int(trainer.global_step),
                controls={"learning_rate": list(model.used_lrs)},
            )
            mode = "agent" if agent_controlled else "native"
            runs[mode] = (trainer, model, callback, observer)
            return BackendStopEvidence(evidence, stop_signal_steps=tuple(observer.signal_steps))

        return _run

    assert_backend_stop_contract(
        capabilities,
        expected_stop_step=stop_step,
        native_reference=_scenario(agent_controlled=False),
        agent_controlled=_scenario(agent_controlled=True),
        values_equal=_values_equal,
    )
    assert runs["native"][0].global_step == runs["agent"][0].global_step == stop_step


@pytest.mark.parametrize("accelerator", ["cpu", "gpu"])
@pytest.mark.parametrize("seed", [913, 2718, 4049])
def test_lightning_native_observation_and_agent_lr_match_native_references(
    tmp_path: Path, accelerator: str, seed: int
) -> None:
    if accelerator == "gpu" and not torch.cuda.is_available():
        pytest.skip("Lightning CUDA control check requires an available CUDA device")

    probe_optimizer = torch.optim.SGD(nn.Linear(2, 2).parameters(), lr=INITIAL_LR, momentum=0.9)
    probe = (
        Experiment("lightning-backend-contract-probe")
        .artifacts(tmp_path / "contract-probe")
        .optimizer("sgd", learning_rate=INITIAL_LR)
        .goal(primary_metric="loss", direction="min", max_steps=STEPS)
        .interventions(
            InterventionPolicy.learning_rate(max_calls=1, cooldown_steps=0, min_lr=1e-5, max_lr=0.2)
        )
        .foreign_adapter(optimizer=probe_optimizer)
    )
    capabilities = probe.capabilities()
    probe.finish()

    runs = {}

    def _scenario(mode: str):
        def _run_case() -> BackendTrainingEvidence:
            evidence, used_lrs, adapter = _run(
                mode,
                tmp_path / f"{mode}-seed-{seed}",
                seed=seed,
                accelerator=accelerator,
            )
            runs[mode] = (evidence, used_lrs, adapter)
            return evidence

        return _run_case

    assert_backend_update_contract(
        capabilities,
        action="adjust_learning_rate",
        expected_control=[INITIAL_LR, CONTROLLED_LR, CONTROLLED_LR],
        native_baseline=_scenario("baseline"),
        observe_only=_scenario("observe"),
        native_reference=_scenario("native_controlled"),
        agent_controlled=_scenario("agent"),
        values_equal=_values_equal,
    )

    baseline, baseline_lrs, _ = runs["baseline"]
    observed, observed_lrs, observe_adapter = runs["observe"]
    assert baseline_lrs == observed_lrs == [INITIAL_LR] * STEPS
    assert observe_adapter is not None
    assert observe_adapter.bridge.state.status == "max_steps_reached"

    controlled, controlled_lrs, agent_adapter = runs["agent"]
    native_reference, native_lrs, _ = runs["native_controlled"]
    expected_lrs = [INITIAL_LR, CONTROLLED_LR, CONTROLLED_LR]
    assert controlled_lrs == native_lrs == expected_lrs
    assert not _values_equal(baseline.model_state, controlled.model_state)
    assert agent_adapter is not None
    assert agent_adapter.bridge.intervention_tracker.counts == {"adjust_learning_rate": 1}


@pytest.mark.parametrize("accelerator", ["cpu", "gpu"])
def test_lightning_native_checkpoint_resumes_matching_wetrain_sidecar(
    tmp_path: Path, accelerator: str
) -> None:
    if accelerator == "gpu" and not torch.cuda.is_available():
        pytest.skip("Lightning CUDA checkpoint recovery requires an available CUDA device")

    controlled_step = 3
    resume_lr = 0.025
    max_steps = 4

    class _ResumeAgent(BaseAgent):
        name = "lightning-sidecar-resume"

        def __init__(self) -> None:
            self.triggered = False
            self.observed_steps: list[int] = []
            self._set_checkpoint_config({"controlled_step": controlled_step, "learning_rate": resume_lr})

        def observe(self, state) -> None:
            if not self.observed_steps or self.observed_steps[-1] != state.step:
                self.observed_steps.append(state.step)

        def decide(self, graph, state):
            if state.step == controlled_step and not self.triggered:
                return AgentDecision(
                    "adjust_learning_rate",
                    "resume the governed Lightning LR decision from its native checkpoint",
                    {"learning_rate": resume_lr},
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
                raise ValueError("invalid Lightning resume-agent state")

        def load_checkpoint_state(self, state) -> None:
            self.validate_checkpoint_state(state)
            self.triggered = state["triggered"]
            self.observed_steps = list(state["observed_steps"])

    class _Classifier(pl.LightningModule):
        def __init__(self, artifact_root: Path) -> None:
            super().__init__()
            self.network = nn.Linear(2, 2)
            self.training_losses: list[float] = []
            experiment = (
                Experiment("lightning-native-joint-resume")
                .artifacts(artifact_root)
                .optimizer("sgd", learning_rate=INITIAL_LR)
                .goal(primary_metric="loss", direction="min", max_steps=max_steps)
                .interventions(
                    InterventionPolicy.learning_rate(
                        max_calls=1,
                        cooldown_steps=0,
                        min_lr=1e-5,
                        max_lr=0.2,
                    )
                )
                .agent(_ResumeAgent())
            )
            self.wetrain_callback = build_lightning_callback(experiment.foreign_adapter())
            self.used_lrs: list[float] = []

        def training_step(self, batch, batch_idx):
            features, labels = batch
            optimizer = self.trainer.optimizers[0]
            self.used_lrs.append(float(optimizer.param_groups[0]["lr"]))
            loss = nn.functional.cross_entropy(self.network(features), labels)
            self.training_losses.append(float(loss.detach()))
            return loss

        def configure_optimizers(self):
            return torch.optim.SGD(self.parameters(), lr=INITIAL_LR, momentum=0.9)

    class _StopAtStep(pl.Callback):
        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx) -> None:
            if trainer.global_step == 2:
                trainer.should_stop = True

    class _ObserveRestoredState(pl.Callback):
        def __init__(self) -> None:
            self.contexts: list[tuple[int, int, dict[str, object]]] = []

        def on_train_start(self, trainer, pl_module) -> None:
            adapter = pl_module.wetrain_callback.adapter
            agent = adapter.bridge.agents[0]
            self.contexts.append(
                (
                    int(trainer.global_step),
                    int(adapter.bridge.state.step),
                    deepcopy(agent.checkpoint_state()),
                )
            )

    class _TwoBatchEpochData(Dataset):
        def __len__(self) -> int:
            return 2

        def __getitem__(self, index: int):
            return _FixedClassificationData()[index]

    def _make_trainer(
        artifact_root: Path,
        checkpoint_dir: Path,
        *,
        stop_at_two: bool = False,
    ):
        torch.manual_seed(431)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(431)
        model = _Classifier(artifact_root)
        resume_observer = _ObserveRestoredState()
        callbacks = [model.wetrain_callback, resume_observer]
        if stop_at_two:
            # The WeTrain observer must run before ModelCheckpoint snapshots step 2.
            callbacks.extend(
                [
                    pl.callbacks.ModelCheckpoint(
                        dirpath=str(checkpoint_dir),
                        every_n_train_steps=2,
                        save_top_k=-1,
                        save_on_train_epoch_end=False,
                        filename="step={step}",
                        auto_insert_metric_name=False,
                    ),
                    _StopAtStep(),
                ]
            )
        else:
            callbacks.append(
                pl.callbacks.ModelCheckpoint(
                    dirpath=str(checkpoint_dir),
                    every_n_train_steps=2,
                    save_top_k=-1,
                    save_on_train_epoch_end=False,
                    filename="step={step}",
                    auto_insert_metric_name=False,
                )
            )
        trainer = pl.Trainer(
            accelerator=accelerator,
            devices=1,
            max_steps=max_steps,
            max_epochs=4,
            limit_train_batches=2,
            logger=False,
            enable_progress_bar=False,
            enable_model_summary=False,
            num_sanity_val_steps=0,
            deterministic=True,
            log_every_n_steps=1,
            callbacks=callbacks,
        )
        expected_device = "cuda" if accelerator == "gpu" else "cpu"
        assert trainer.strategy.root_device.type == expected_device
        return trainer, model, resume_observer

    probe_optimizer = torch.optim.SGD(nn.Linear(2, 2).parameters(), lr=INITIAL_LR, momentum=0.9)
    probe = (
        Experiment("lightning-native-joint-resume")
        .artifacts(tmp_path / "contract-probe")
        .optimizer("sgd", learning_rate=INITIAL_LR)
        .goal(primary_metric="loss", direction="min", max_steps=max_steps)
        .interventions(
            InterventionPolicy.learning_rate(
                max_calls=1,
                cooldown_steps=0,
                min_lr=1e-5,
                max_lr=0.2,
            )
        )
        .agent(_ResumeAgent())
        .foreign_adapter(optimizer=probe_optimizer)
    )
    capabilities = probe.capabilities()
    probe.finish(status="stopped")

    runs = {}

    def _training_evidence(trainer, model, trajectory, controls) -> BackendTrainingEvidence:
        return BackendTrainingEvidence(
            model_state={name: value.detach().clone() for name, value in model.state_dict().items()},
            optimizer_state=deepcopy(trainer.optimizers[0].state_dict()),
            trajectory=list(trajectory),
            updates=int(trainer.global_step),
            controls={"adjust_learning_rate": list(controls)},
        )

    def _run_uninterrupted() -> BackendRecoveryEvidence:
        trainer, model, observer = _make_trainer(
            tmp_path / "baseline-artifacts",
            tmp_path / "baseline-native",
        )
        trainer.fit(
            model,
            train_dataloaders=DataLoader(_TwoBatchEpochData(), batch_size=1, shuffle=False),
        )
        assert trainer.global_step == max_steps
        evidence = _training_evidence(trainer, model, model.training_losses, model.used_lrs)
        adapter = model.wetrain_callback.adapter
        agent = adapter.bridge.agents[0]
        runs["baseline"] = (trainer, model, observer)
        return BackendRecoveryEvidence(
            evidence,
            agent_state=agent.checkpoint_state(),
            governance_state=adapter.bridge.intervention_tracker.to_dict(),
        )

    def _run_interrupted_resumed() -> BackendRecoveryEvidence:
        artifact_root = tmp_path / "split-artifacts"
        checkpoint_dir = tmp_path / "native-checkpoints"
        split_trainer, split_model, split_observer = _make_trainer(
            artifact_root,
            checkpoint_dir,
            stop_at_two=True,
        )
        split_trainer.fit(
            split_model,
            train_dataloaders=DataLoader(_TwoBatchEpochData(), batch_size=1, shuffle=False),
        )
        assert split_trainer.global_step == 2
        native_checkpoints = list(checkpoint_dir.glob("*.ckpt"))
        assert len(native_checkpoints) == 1
        native_payload = torch.load(native_checkpoints[0], map_location="cpu", weights_only=False)
        assert native_payload["wetrain_control_checkpoint"] == {
            "schema_version": 1,
            "experiment": "lightning-native-joint-resume",
            "step": 2,
        }
        split_adapter = split_model.wetrain_callback.adapter
        sidecar = split_adapter.bridge.checkpoint_manager.load_step(2)
        assert sidecar is not None
        assert sidecar["state"]["step"] == 2
        assert sidecar["agent_state"]["entries"][0]["state"] == {
            "triggered": False,
            "observed_steps": [1, 2],
        }

        resumed_trainer, resumed_model, resumed_observer = _make_trainer(artifact_root, checkpoint_dir)
        resumed_trainer.fit(
            resumed_model,
            train_dataloaders=DataLoader(_TwoBatchEpochData(), batch_size=1, shuffle=False),
            ckpt_path=str(native_checkpoints[0]),
        )
        assert resumed_trainer.global_step == max_steps
        full_losses = split_model.training_losses + resumed_model.training_losses
        full_lrs = split_model.used_lrs + resumed_model.used_lrs
        evidence = _training_evidence(resumed_trainer, resumed_model, full_losses, full_lrs)
        resumed_adapter = resumed_model.wetrain_callback.adapter
        resumed_agent = resumed_adapter.bridge.agents[0]
        expected_resume_context = [
            (2, 2, {"triggered": False, "observed_steps": [1, 2]})
        ]
        native_loaded = len(resumed_observer.contexts) == 1 and resumed_observer.contexts[0][0] == 2
        sidecar_loaded = resumed_observer.contexts == expected_resume_context
        assert split_observer.contexts == [(0, 0, {"triggered": False, "observed_steps": []})]
        runs["recovered"] = (
            split_trainer,
            split_model,
            split_observer,
            resumed_trainer,
            resumed_model,
            resumed_observer,
        )
        return BackendRecoveryEvidence(
            evidence,
            agent_state=resumed_agent.checkpoint_state(),
            governance_state=resumed_adapter.bridge.intervention_tracker.to_dict(),
            resumed_from_step=2,
            native_checkpoint_loaded=native_loaded,
            wetrain_sidecar_loaded=sidecar_loaded,
        )

    def _values_equal(left, right) -> bool:
        if isinstance(left, torch.Tensor) and isinstance(right, torch.Tensor):
            return bool(torch.allclose(left, right, rtol=1e-6, atol=1e-7))
        if isinstance(left, Mapping) and isinstance(right, Mapping):
            return left.keys() == right.keys() and all(_values_equal(left[key], right[key]) for key in left)
        if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
            return len(left) == len(right) and all(
                _values_equal(a, b) for a, b in zip(left, right, strict=True)
            )
        if isinstance(left, float) and isinstance(right, float):
            return isclose(left, right, rel_tol=1e-7, abs_tol=1e-9)
        return left == right

    assert_backend_recovery_contract(
        capabilities,
        resumed_from_step=2,
        final_step=max_steps,
        uninterrupted=_run_uninterrupted,
        interrupted_resumed=_run_interrupted_resumed,
        values_equal=_values_equal,
    )

    baseline_trainer, baseline_model, _ = runs["baseline"]
    split_trainer, split_model, _, resumed_trainer, resumed_model, resumed_observer = runs["recovered"]
    assert baseline_trainer.global_step == resumed_trainer.global_step == max_steps
    assert split_trainer.global_step == 2
    assert split_model.used_lrs + resumed_model.used_lrs == baseline_model.used_lrs == [
        INITIAL_LR,
        INITIAL_LR,
        INITIAL_LR,
        resume_lr,
    ]
    assert resumed_observer.contexts == [
        (2, 2, {"triggered": False, "observed_steps": [1, 2]})
    ]


def _run_validation_control_trial(tmp_path: Path, mode: str):
    class _ValidationClassifier(pl.LightningModule):
        def __init__(self) -> None:
            super().__init__()
            self.network = nn.Linear(2, 2)
            self.used_lrs: list[float] = []

        def training_step(self, batch, batch_idx):
            features, labels = batch
            self.used_lrs.append(float(self.trainer.optimizers[0].param_groups[0]["lr"]))
            return nn.functional.cross_entropy(self.network(features), labels)

        def validation_step(self, batch, batch_idx):
            features, labels = batch
            loss = nn.functional.cross_entropy(self.network(features), labels)
            self.log("val_loss", loss, on_step=False, on_epoch=True, sync_dist=True)
            return loss

        def configure_optimizers(self):
            return torch.optim.SGD(self.parameters(), lr=INITIAL_LR, momentum=0.9)

    class _ValidationLR(BaseAgent):
        name = "lightning-validation-lr"

        def __init__(self) -> None:
            self.triggered_steps: list[int] = []

        def decide(self, graph, state):
            if state.step == 2 and state.metric("val_loss") is not None:
                self.triggered_steps.append(state.step)
                return AgentDecision(
                    "adjust_learning_rate",
                    "verify validation-driven Lightning control",
                    {"learning_rate": CONTROLLED_LR},
                )
            return None

        def apply(self, graph, mutations, decision):
            mutations.set_learning_rate(decision.payload["learning_rate"])

    class _NativeValidationLR(pl.Callback):
        def on_validation_end(self, trainer, pl_module) -> None:
            if int(trainer.global_step) == 2:
                for group in trainer.optimizers[0].param_groups:
                    group["lr"] = CONTROLLED_LR

    class _NativeValidationStop(pl.Callback):
        def on_validation_end(self, trainer, pl_module) -> None:
            if int(trainer.global_step) == 2:
                trainer.should_stop = True

    torch.manual_seed(5401)
    model = _ValidationClassifier()
    callbacks = []
    callback = None
    agent = None
    if mode in {"observe", "agent", "goal_stop"}:
        goal_args = {
            "primary_metric": "val_loss",
            "direction": "min",
            "max_steps": STEPS + 1,
        }
        if mode == "goal_stop":
            goal_args["target"] = 100.0
        experiment = (
            Experiment(f"lightning-validation-{mode}")
            .artifacts(tmp_path / f"artifacts-{mode}")
            .optimizer("sgd", learning_rate=INITIAL_LR)
            .goal(**goal_args)
        )
        if mode == "agent":
            agent = _ValidationLR()
            experiment.interventions(
                InterventionPolicy.learning_rate(
                    max_calls=1,
                    cooldown_steps=0,
                    min_lr=1e-5,
                    max_lr=0.2,
                )
            ).agent(agent)
        callback = build_lightning_callback(experiment.foreign_adapter())
        callbacks.append(callback)
    elif mode == "native_controlled":
        callbacks.append(_NativeValidationLR())
    elif mode == "native_stop":
        callbacks.append(_NativeValidationStop())
    elif mode != "baseline":
        raise ValueError(f"unsupported validation-control mode: {mode}")

    trainer = pl.Trainer(
        accelerator="cpu",
        devices=1,
        max_steps=STEPS + 1,
        max_epochs=3,
        limit_train_batches=STEPS + 1,
        limit_val_batches=2,
        val_check_interval=2,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        deterministic=True,
        callbacks=callbacks,
    )
    loader = DataLoader(_FixedClassificationData(), batch_size=2, shuffle=False)
    trainer.fit(model, train_dataloaders=loader, val_dataloaders=loader)
    return trainer, model, callback, agent


def test_lightning_validation_metric_drives_agent_lr_before_next_update(tmp_path: Path) -> None:
    baseline, baseline_model, _, _ = _run_validation_control_trial(tmp_path, "baseline")
    observed, observed_model, observe_callback, _ = _run_validation_control_trial(tmp_path, "observe")
    controlled, controlled_model, agent_callback, agent = _run_validation_control_trial(tmp_path, "agent")
    native, native_model, _, _ = _run_validation_control_trial(tmp_path, "native_controlled")

    assert baseline.global_step == observed.global_step == controlled.global_step == native.global_step == STEPS + 1
    assert baseline_model.used_lrs == observed_model.used_lrs == [INITIAL_LR] * (STEPS + 1)
    assert controlled_model.used_lrs == native_model.used_lrs == [
        INITIAL_LR,
        INITIAL_LR,
        CONTROLLED_LR,
        CONTROLLED_LR,
    ]
    assert _values_equal(baseline_model.state_dict(), observed_model.state_dict())
    assert _values_equal(native_model.state_dict(), controlled_model.state_dict())
    assert observe_callback is not None
    assert observe_callback.adapter.bridge.state.metric("val_loss") is not None
    assert agent_callback is not None
    assert agent is not None and agent.triggered_steps == [2]
    assert agent_callback.adapter.bridge.intervention_tracker.counts == {"adjust_learning_rate": 1}


def test_lightning_validation_goal_stops_at_matching_native_update(tmp_path: Path) -> None:
    controlled, controlled_model, callback, _ = _run_validation_control_trial(tmp_path, "goal_stop")
    native, native_model, _, _ = _run_validation_control_trial(tmp_path, "native_stop")

    assert controlled.global_step == native.global_step == 2
    assert controlled_model.used_lrs == native_model.used_lrs == [INITIAL_LR, INITIAL_LR]
    assert _values_equal(controlled_model.state_dict(), native_model.state_dict())
    assert callback is not None and callback.last_result is not None
    assert callback.last_result.goal_reached and callback.last_result.should_stop


def test_lightning_manual_multiple_optimizers_share_governed_lr_control(tmp_path: Path) -> None:
    initial_lrs = (INITIAL_LR, INITIAL_LR / 4)
    controlled_lrs = (CONTROLLED_LR, CONTROLLED_LR / 4)

    class _TwoOptimizerModule(pl.LightningModule):
        automatic_optimization = False

        def __init__(self, mode: str) -> None:
            super().__init__()
            self.left = nn.Linear(2, 1)
            self.right = nn.Linear(2, 1)
            self.mode = mode
            self.used_lrs: list[tuple[float, float]] = []
            self.losses: list[float] = []

        def configure_optimizers(self):
            return [
                torch.optim.SGD(self.left.parameters(), lr=initial_lrs[0], momentum=0.9),
                torch.optim.SGD(self.right.parameters(), lr=initial_lrs[1], momentum=0.9),
            ]

        def training_step(self, batch, batch_idx):
            features, labels = batch
            optimizers = self.optimizers()
            if self.mode == "native_controlled" and batch_idx == 1:
                for optimizer, lr in zip(optimizers, controlled_lrs, strict=True):
                    for group in optimizer.param_groups:
                        group["lr"] = lr

            self.used_lrs.append(
                tuple(float(optimizer.param_groups[0]["lr"]) for optimizer in optimizers)
            )
            targets = labels.to(dtype=features.dtype).unsqueeze(-1)
            left_optimizer, right_optimizer = optimizers
            left_optimizer.zero_grad()
            left_loss = nn.functional.mse_loss(self.left(features), targets)
            self.manual_backward(left_loss)
            left_optimizer.step()

            right_optimizer.zero_grad()
            right_loss = nn.functional.mse_loss(self.right(features), targets * 0.5)
            self.manual_backward(right_loss)
            right_optimizer.step()

            total_loss = left_loss + right_loss
            self.losses.append(float(total_loss.detach().cpu()))
            return {"loss": total_loss.detach()}

    def run(mode: str):
        torch.manual_seed(9761)
        model = _TwoOptimizerModule(mode)
        callbacks = []
        callback = None
        if mode in {"observe", "agent"}:
            experiment = (
                Experiment(f"lightning-two-optimizer-{mode}")
                .artifacts(tmp_path / f"artifacts-{mode}")
                .optimizer("sgd", learning_rate=initial_lrs[0])
                .goal(primary_metric="loss", direction="min", max_steps=4)
            )
            if mode == "agent":
                class _SetSharedLR(BaseAgent):
                    name = "lightning-multiple-optimizer-lr-agent"

                    def decide(self, graph, state):
                        if state.step == 2:
                            return AgentDecision(
                                "adjust_learning_rate",
                                "scale all native optimizer groups at the batch boundary",
                                {"learning_rate": controlled_lrs[0]},
                            )
                        return None

                    def apply(self, graph, mutations, decision):
                        mutations.set_learning_rate(decision.payload["learning_rate"])

                experiment.interventions(
                    InterventionPolicy.learning_rate(
                        max_calls=1,
                        cooldown_steps=0,
                        min_lr=1e-5,
                        max_lr=0.2,
                    )
                ).agent(_SetSharedLR())
            callback = build_lightning_callback(experiment.foreign_adapter())
            callbacks.append(callback)

        trainer = pl.Trainer(
            accelerator="cpu",
            devices=1,
            max_steps=4,
            max_epochs=1,
            limit_train_batches=2,
            logger=False,
            enable_checkpointing=False,
            enable_progress_bar=False,
            enable_model_summary=False,
            num_sanity_val_steps=0,
            deterministic=True,
            callbacks=callbacks,
        )
        trainer.fit(model, train_dataloaders=DataLoader(_FixedClassificationData(), batch_size=3))
        return trainer, model, callback

    baseline, baseline_model, _ = run("baseline")
    observed, observed_model, observe_callback = run("observe")
    controlled, controlled_model, agent_callback = run("agent")
    native, native_model, _ = run("native_controlled")

    assert baseline.global_step == observed.global_step == controlled.global_step == native.global_step == 4
    assert baseline_model.used_lrs == observed_model.used_lrs == [initial_lrs, initial_lrs]
    assert controlled_model.used_lrs == native_model.used_lrs == [initial_lrs, controlled_lrs]
    assert _values_equal(baseline_model.state_dict(), observed_model.state_dict())
    assert _values_equal(native_model.state_dict(), controlled_model.state_dict())
    assert _values_equal(
        [optimizer.state_dict() for optimizer in native.optimizers],
        [optimizer.state_dict() for optimizer in controlled.optimizers],
    )
    assert observe_callback is not None
    assert observe_callback.adapter.bridge.state.step == 4
    assert agent_callback is not None
    assert agent_callback.adapter.bridge.state.step == 4
    assert agent_callback.adapter.bridge.intervention_tracker.counts == {"adjust_learning_rate": 1}


def test_lightning_scheduler_disables_unbound_lr_writeback(tmp_path: Path) -> None:
    from types import SimpleNamespace

    optimizer = SimpleNamespace(param_groups=[{"lr": INITIAL_LR}])
    adapter = (
        Experiment("lightning-scheduler-binding-required")
        .artifacts(tmp_path)
        .optimizer("sgd", learning_rate=INITIAL_LR)
        .goal(primary_metric="loss", direction="min", max_steps=2)
        .foreign_adapter()
    )
    callback = build_lightning_callback(adapter)
    trainer = SimpleNamespace(
        global_step=0,
        optimizers=[optimizer],
        lr_scheduler_configs=[object()],
    )

    callback.on_train_start(trainer, SimpleNamespace())

    capability = callback.adapter.capabilities().for_action("adjust_learning_rate")
    assert not capability.supported
    assert "LearningRateBinding" in adapter.bridge.state.diagnostics["lightning_lr_writeback_disabled"]


@pytest.mark.parametrize("with_native_session", [False, True])
def test_lightning_native_exception_latches_foreign_adapter(
    tmp_path: Path,
    with_native_session: bool,
) -> None:
    class _FailingClassifier(pl.LightningModule):
        def __init__(self) -> None:
            super().__init__()
            self.network = nn.Linear(2, 2)

        def training_step(self, batch, batch_idx):
            raise RuntimeError("native Lightning training step failed")

        def configure_optimizers(self):
            return torch.optim.SGD(self.parameters(), lr=INITIAL_LR)

    experiment = (
        Experiment("lightning-native-failure")
        .artifacts(tmp_path)
        .optimizer("sgd", learning_rate=INITIAL_LR)
        .goal(primary_metric="loss", direction="min", max_steps=1)
        .agent(RecoveryAgent())
    )
    adapter = experiment.foreign_adapter()
    callback = build_lightning_callback(adapter)
    trainer = pl.Trainer(
        accelerator="cpu",
        devices=1,
        max_steps=1,
        max_epochs=1,
        limit_train_batches=1,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        num_sanity_val_steps=0,
        callbacks=[callback],
    )

    with pytest.raises(RuntimeError, match="native Lightning training step failed"):
        if with_native_session:
            with adapter.native_training_session():
                trainer.fit(
                    _FailingClassifier(),
                    train_dataloaders=DataLoader(_FixedClassificationData(), batch_size=2),
                )
        else:
            trainer.fit(
                _FailingClassifier(),
                train_dataloaders=DataLoader(_FixedClassificationData(), batch_size=2),
            )

    assert adapter.bridge.state.status == "failed"
    assert adapter.bridge.state.diagnostics["can_recover"] is False
    assert adapter.bridge.state.diagnostics["mutation_recovery_required"] is True
    assert adapter.bridge.state.diagnostics["foreign_control_error"]["phase"] == "native-training"
    with pytest.raises(RuntimeError, match="recovery is required"):
        adapter.report_step({"loss": 1.0}, step=1)
