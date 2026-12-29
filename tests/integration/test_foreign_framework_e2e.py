"""End-to-end foreign adapter integrations (YOLO simulated + HF offline)."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

from wetrain import (
    AdaptiveLRAgent,
    AgentDecision,
    BaseAgent,
    DataWeightsBinding,
    Experiment,
    GradientClipAgent,
    InterventionPolicy,
    InterventionRule,
    NativeControlBinding,
    NumericLimit,
    WorkUnit,
)
from wetrain.integrations import (
    HoldLRScheduler,
    attach_yolo_callbacks,
    build_hf_trainer_callback,
    build_yolo_adapter,
)
from wetrain.testing import (
    BackendRecoveryEvidence,
    BackendStopEvidence,
    BackendTrainingEvidence,
    assert_backend_recovery_contract,
    assert_backend_stop_contract,
    assert_backend_update_contract,
)

pytestmark = pytest.mark.integration


def test_yolo_simulated_trainer_end_to_end(tmp_path: Path) -> None:
    exp = (
        Experiment("yolo-e2e")
        .artifacts(tmp_path)
        .optimizer("sgd", learning_rate=0.02)
        .goal(primary_metric="loss", direction="min", max_steps=10)
        .interventions(
            InterventionPolicy.learning_rate(max_calls=5, cooldown_steps=1, min_lr=1e-5, max_lr=0.05)
        )
        .agent(AdaptiveLRAgent(patience=1, reduce_factor=0.5, min_delta=0.0))
    )
    callbacks = build_yolo_adapter(exp.bridge())
    optimizer = SimpleNamespace(param_groups=[{"lr": 0.02}])
    trainer = SimpleNamespace(
        epoch=0,
        metrics={"loss": 1.0},
        optimizer=optimizer,
        stop_training=False,
        stop=False,
    )

    class _FakeYOLO:
        def __init__(self) -> None:
            self.hooks: dict[str, list] = {}

        def add_callback(self, name: str, fn: object) -> None:
            self.hooks.setdefault(name, []).append(fn)

        def fire(self, name: str) -> None:
            for fn in self.hooks.get(name, []):
                fn(trainer)

    yolo = _FakeYOLO()
    attach_yolo_callbacks(yolo, callbacks)
    assert "on_train_start" in yolo.hooks
    yolo.fire("on_train_start")
    assert callbacks.adapter.optimizer is optimizer

    for epoch in range(4):
        trainer.epoch = epoch
        trainer.metrics = {"loss": 1.0}
        yolo.fire("on_train_epoch_start")
        yolo.fire("on_fit_epoch_end")

    yolo.fire("on_train_end")
    assert callbacks.adapter.bridge.state.step >= 1
    assert optimizer.param_groups[0]["lr"] <= 0.02 + 1e-12


@pytest.mark.skipif(
    __import__("importlib").util.find_spec("ultralytics") is None
    or __import__("importlib").util.find_spec("torch") is None,
    reason="ultralytics or torch not installed",
)
@pytest.mark.parametrize("device", ["cpu", "cuda"], ids=["cpu", "cuda"])
def test_real_ultralytics_yolo_lr_and_stop_match_native_references(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, device: str
) -> None:
    """Exercise native YOLO CPU/CUDA updates without model or data downloads."""
    import shutil

    monkeypatch.setenv("YOLO_CONFIG_DIR", str(tmp_path / "ultralytics-config"))
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path / "matplotlib-config"))
    monkeypatch.setenv("WANDB_MODE", "disabled")

    import torch
    from matplotlib import font_manager
    from PIL import Image, ImageDraw
    from ultralytics import YOLO  # type: ignore[import-not-found]
    from ultralytics.utils import LOGGER, USER_CONFIG_DIR  # type: ignore[import-not-found]

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")

    USER_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(font_manager.findfont("DejaVu Sans"), USER_CONFIG_DIR / "Arial.ttf")
    LOGGER.setLevel("ERROR")

    initial_lr = 0.01
    controlled_lr = 0.0025
    epochs = 2
    stop_step = 1

    class _OneStepLR(BaseAgent):
        name = "ultralytics-native-update-reference"

        def decide(self, graph, state):
            if state.step == 1:
                return AgentDecision(
                    "adjust_learning_rate",
                    "verify the next native YOLO epoch uses the governed LR",
                    {"learning_rate": controlled_lr},
                )
            return None

        def apply(self, graph, mutations, decision):
            mutations.set_learning_rate(decision.payload["learning_rate"])

    class _ManualNativeLR:
        def __init__(self) -> None:
            self.changed = False

        def __call__(self, trainer) -> None:
            if int(getattr(trainer, "epoch", -1)) == 0 and not self.changed:
                groups = trainer.optimizer.param_groups
                reference_lr = float(groups[0]["lr"])
                for group in groups:
                    group["lr"] = controlled_lr * (float(group["lr"]) / reference_lr)
                scheduler = trainer.scheduler
                next_epoch = scheduler.last_epoch + 1
                scheduler.base_lrs[:] = [
                    float(group["lr"]) / float(lr_lambda(next_epoch))
                    for group, lr_lambda in zip(
                        trainer.optimizer.param_groups,
                        scheduler.lr_lambdas,
                        strict=True,
                    )
                ]
                self.changed = True

    class _StopAtFirstEpoch(BaseAgent):
        name = "ultralytics-stop-at-native-epoch-agent"

        def decide(self, graph, state):
            if state.step == stop_step:
                return AgentDecision("stop_training", "stop after the configured native YOLO epoch")
            return None

        def apply(self, graph, mutations, decision):
            mutations.request_stop(decision.reason, status="max_steps_reached")

    class _NativeStopAtFirstEpoch:
        def __call__(self, trainer) -> None:
            if int(getattr(trainer, "epoch", -1)) + 1 == stop_step:
                trainer.stop = True

    class _ObserveStopSignal:
        def __init__(self, signal_steps: list[int]) -> None:
            self.signal_steps = signal_steps

        def __call__(self, trainer) -> None:
            step = int(getattr(trainer, "epoch", -1)) + 1
            if trainer.stop and (not self.signal_steps or self.signal_steps[-1] != step):
                self.signal_steps.append(step)

    data_root = tmp_path / "dataset"
    for split in ("train", "val"):
        image_dir = data_root / "images" / split
        label_dir = data_root / "labels" / split
        image_dir.mkdir(parents=True)
        label_dir.mkdir(parents=True)
        for index in range(2):
            image = Image.new("RGB", (64, 64), (20, 20, 20))
            draw = ImageDraw.Draw(image)
            draw.rectangle((20 + index, 20, 44 + index, 44), fill=(230, 80, 40))
            image.save(image_dir / f"{index}.jpg")
            (label_dir / f"{index}.txt").write_text("0 0.5 0.5 0.375 0.375\n", encoding="utf-8")
    data_config = data_root / "data.yaml"
    data_config.write_text(
        f"path: {data_root.as_posix()}\ntrain: images/train\nval: images/val\nnames:\n  0: object\n",
        encoding="utf-8",
    )

    def _run(mode: str):
        torch.manual_seed(731)
        model = YOLO("yolo26n.yaml", verbose=False)
        used_lrs: list[float] = []
        optimizer_steps: list[int] = []
        training_losses: list[float | dict[str, float]] = []
        stop_signal_steps: list[int] = []
        callback = None
        experiment = (
            Experiment(f"ultralytics-yolo-{mode}")
            .artifacts(tmp_path / f"artifacts-{mode}")
            .optimizer("sgd", learning_rate=initial_lr)
            .goal(primary_metric="map50", direction="max", max_steps=epochs)
            .interventions(
                InterventionPolicy.learning_rate(
                    max_calls=1,
                    cooldown_steps=0,
                    min_lr=1e-5,
                    max_lr=0.1,
                )
            )
        )
        if mode in {"observe", "agent", "stop_agent"}:
            if mode == "agent":
                experiment.agent(_OneStepLR())
            elif mode == "stop_agent":
                experiment.agent(_StopAtFirstEpoch())
            callback = build_yolo_adapter(experiment.bridge())
            attach_yolo_callbacks(model, callback)
        elif mode == "native_controlled":
            model.add_callback("on_fit_epoch_end", _ManualNativeLR())
        elif mode == "native_stop":
            model.add_callback("on_fit_epoch_end", _NativeStopAtFirstEpoch())

        if mode in {"stop_agent", "native_stop"}:
            model.add_callback("on_fit_epoch_end", _ObserveStopSignal(stop_signal_steps))

        def _count_optimizer_steps(trainer) -> None:
            register_hook = getattr(trainer.optimizer, "register_step_post_hook", None)
            if not callable(register_hook):
                raise AssertionError("Ultralytics optimizer does not expose step post-hooks")
            register_hook(lambda *_args, **_kwargs: optimizer_steps.append(len(optimizer_steps) + 1))

        def _record_lr(trainer) -> None:
            used_lrs.append(float(trainer.optimizer.param_groups[0]["lr"]))

        def _record_loss(trainer) -> None:
            loss = getattr(trainer, "tloss", None)
            if isinstance(loss, Mapping):
                training_losses.append({
                    str(name): float(torch.as_tensor(value).detach().float().mean().cpu())
                    for name, value in loss.items()
                })
            elif loss is not None:
                training_losses.append(float(torch.as_tensor(loss).detach().float().mean().cpu()))

        model.add_callback("on_train_batch_start", _record_lr)
        model.add_callback("on_train_batch_end", _record_loss)
        model.add_callback("on_train_start", _count_optimizer_steps)
        model.train(
            data=str(data_config),
            epochs=epochs,
            imgsz=64,
            batch=2,
            device=device,
            project=str(tmp_path / f"runs-{mode}"),
            name="train",
            exist_ok=True,
            verbose=False,
            workers=0,
            plots=False,
            save=mode in {"native_stop", "stop_agent"},
            val=True,
            pretrained=False,
            optimizer="SGD",
            lr0=initial_lr,
            lrf=0.5,
            momentum=0.9,
            augment=False,
            mosaic=0.0,
            fliplr=0.0,
            flipud=0.0,
            translate=0.0,
            scale=0.0,
            hsv_h=0.0,
            hsv_s=0.0,
            hsv_v=0.0,
            seed=731,
            deterministic=True,
            amp=False,
            warmup_epochs=0,
            close_mosaic=0,
        )
        trainer = model.trainer
        if len(optimizer_steps) != len(used_lrs):
            raise AssertionError(
                f"captured {len(used_lrs)} batch LR values for {len(optimizer_steps)} optimizer updates"
            )
        evidence = BackendTrainingEvidence(
            model_state={name: value.detach().clone() for name, value in model.model.state_dict().items()},
            optimizer_state=deepcopy(trainer.optimizer.state_dict()),
            trajectory={"training_loss": training_losses},
            updates=len(optimizer_steps),
            controls={"adjust_learning_rate": used_lrs},
        )
        return evidence, callback, stop_signal_steps

    probe_optimizer = torch.optim.SGD(torch.nn.Linear(1, 1).parameters(), lr=initial_lr)
    probe = (
        Experiment("yolo-contract-probe")
        .artifacts(tmp_path / "contract-probe")
        .optimizer("sgd", learning_rate=initial_lr)
        .goal(primary_metric="map50", direction="max", max_steps=epochs)
        .interventions(InterventionPolicy.learning_rate(max_calls=1, cooldown_steps=0))
        .foreign_adapter(optimizer=probe_optimizer)
    )
    capabilities = probe.capabilities()
    probe.finish()

    runs = {}

    def _scenario(mode: str):
        def _run_case() -> BackendTrainingEvidence:
            result = _run(mode)
            runs[mode] = result
            return result[0]

        return _run_case

    def _values_equal(left, right) -> bool:
        if torch.is_tensor(left) and torch.is_tensor(right):
            return bool(torch.allclose(left, right, rtol=1e-6, atol=1e-7))
        if isinstance(left, Mapping) and isinstance(right, Mapping):
            return left.keys() == right.keys() and all(_values_equal(left[key], right[key]) for key in left)
        if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
            return len(left) == len(right) and all(
                _values_equal(a, b) for a, b in zip(left, right, strict=True)
            )
        return left == right

    assert_backend_update_contract(
        capabilities,
        action="adjust_learning_rate",
        expected_control=[initial_lr, controlled_lr],
        native_baseline=_scenario("baseline"),
        observe_only=_scenario("observe"),
        native_reference=_scenario("native_controlled"),
        agent_controlled=_scenario("agent"),
        values_equal=_values_equal,
    )
    baseline = runs["baseline"][0]
    observe_callback = runs["observe"][1]
    assert observe_callback.last_result is not None
    assert observe_callback.adapter.bridge.state.step == epochs
    controlled = runs["agent"][0]
    agent_callback = runs["agent"][1]
    assert any(not _values_equal(baseline.model_state[name], controlled.model_state[name]) for name in baseline.model_state)
    assert agent_callback.adapter.bridge.intervention_tracker.counts == {"adjust_learning_rate": 1}

    stop_runs = {}

    def _stop_scenario(mode: str):
        def _run_stop() -> BackendStopEvidence:
            evidence, callback, stop_signal_steps = _run(mode)
            if mode == "stop_agent":
                assert callback is not None and callback.last_result is not None
                assert callback.last_result.should_stop
                assert callback.adapter.bridge.state.step == stop_step
            stop_runs[mode] = (evidence, callback, stop_signal_steps)
            return BackendStopEvidence(evidence, stop_signal_steps=tuple(stop_signal_steps))

        return _run_stop

    assert_backend_stop_contract(
        capabilities,
        expected_stop_step=stop_step,
        native_reference=_stop_scenario("native_stop"),
        agent_controlled=_stop_scenario("stop_agent"),
        values_equal=_values_equal,
    )


@pytest.mark.skipif(
    __import__("importlib").util.find_spec("ultralytics") is None
    or __import__("importlib").util.find_spec("torch") is None,
    reason="ultralytics or torch not installed",
)
def test_real_ultralytics_yolo_consumes_governed_source_weights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Compare live YOLO sampler consumption against native source-weight control."""
    import shutil

    monkeypatch.setenv("YOLO_CONFIG_DIR", str(tmp_path / "ultralytics-config"))
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path / "matplotlib-config"))
    monkeypatch.setenv("WANDB_MODE", "disabled")

    import torch
    from matplotlib import font_manager
    from PIL import Image, ImageDraw
    from ultralytics import YOLO  # type: ignore[import-not-found]
    from ultralytics.data.build import build_dataloader
    from ultralytics.models.yolo.detect.train import DetectionTrainer  # type: ignore[import-not-found]
    from ultralytics.utils import LOGGER, USER_CONFIG_DIR  # type: ignore[import-not-found]

    USER_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(font_manager.findfont("DejaVu Sans"), USER_CONFIG_DIR / "Arial.ttf")
    LOGGER.setLevel("ERROR")

    epochs = 2
    batch_size = 2
    initial_weights = {"easy": 1.0, "hard": 0.0}
    controlled_weights = {"easy": 0.0, "hard": 1.0}
    expected_controls = [initial_weights, controlled_weights]
    expected_sources = [("easy", "easy"), ("hard", "hard")]

    class _MoveToHardSourceAgent(BaseAgent):
        name = "ultralytics-source-weight-agent"

        def decide(self, graph, state):
            if state.step == 1:
                return AgentDecision(
                    "adjust_data_weights",
                    "focus the next YOLO epoch on the hard-example source",
                    {"data_weights": controlled_weights},
                )
            return None

        def apply(self, graph, mutations, decision):
            mutations.set_data_weights(decision.payload["data_weights"])

    class _ManualNativeWeights:
        def __init__(self, source_weights: dict[str, float]) -> None:
            self.source_weights = source_weights

        def __call__(self, trainer) -> None:
            if int(getattr(trainer, "epoch", -1)) == 0:
                self.source_weights.clear()
                self.source_weights.update(controlled_weights)

    class _LiveSourceBatchSampler:
        def __init__(self, dataset, source_weights: dict[str, float]) -> None:
            self.source_weights = source_weights
            self.batch_count = 1
            self.batch_size = batch_size
            self.generator = torch.Generator().manual_seed(8117)
            self.source_indices: dict[str, list[int]] = {"easy": [], "hard": []}
            for index, image_path in enumerate(dataset.im_files):
                source = Path(image_path).stem.split("_", maxsplit=1)[0]
                self.source_indices[source].append(index)
            if any(not indices for indices in self.source_indices.values()):
                raise AssertionError(f"YOLO train dataset did not preserve source groups: {dataset.im_files}")
            self.positions = {source: 0 for source in self.source_indices}
            self.consumed_weights: list[dict[str, float]] = []
            self.consumed_sources: list[str] = []

        def __iter__(self):
            sources = tuple(self.source_indices)
            for _ in range(self.batch_count):
                weights = dict(self.source_weights)
                probabilities = torch.tensor([weights[source] for source in sources], dtype=torch.float64)
                selected = int(torch.multinomial(probabilities, 1, generator=self.generator).item())
                source = sources[selected]
                indices = self.source_indices[source]
                batch_indices = []
                for _ in range(self.batch_size):
                    batch_indices.append(indices[self.positions[source] % len(indices)])
                    self.positions[source] += 1
                self.consumed_weights.append(weights)
                self.consumed_sources.append(source)
                yield batch_indices

        def __len__(self) -> int:
            return self.batch_count

    data_root = tmp_path / "source-dataset"
    source_class = {"easy": 0, "hard": 1}
    for split in ("train", "val"):
        for source, class_id in source_class.items():
            image_dir = data_root / "images" / split / source
            label_dir = data_root / "labels" / split / source
            image_dir.mkdir(parents=True)
            label_dir.mkdir(parents=True)
            image = Image.new("RGB", (64, 64), (30 + class_id * 140, 40, 50))
            draw = ImageDraw.Draw(image)
            draw.rectangle((18, 18, 46, 46), fill=(220, 80 + class_id * 80, 40))
            image.save(image_dir / f"{source}_{split}.jpg")
            (label_dir / f"{source}_{split}.txt").write_text(
                f"{class_id} 0.5 0.5 0.4375 0.4375\n",
                encoding="utf-8",
            )
    data_config = data_root / "data.yaml"
    data_config.write_text(
        f"path: {data_root.as_posix()}\ntrain: images/train\nval: images/val\nnames:\n  0: easy\n  1: hard\n",
        encoding="utf-8",
    )

    runs: dict[str, BackendTrainingEvidence] = {}

    def _run(mode: str) -> BackendTrainingEvidence:
        torch.manual_seed(991)
        model = YOLO("yolo26n.yaml", verbose=False)
        source_weights = dict(initial_weights)
        source_batches: list[tuple[str, ...]] = []
        losses: list[float | dict[str, float]] = []
        optimizer_steps: list[int] = []
        work_unit_batches_seen = [0]
        callback = None
        experiment = (
            Experiment(f"ultralytics-data-weights-{mode}")
            .artifacts(tmp_path / f"artifacts-{mode}")
            .optimizer("sgd", learning_rate=0.01)
            .goal(primary_metric="map50", direction="max", max_steps=epochs)
            .interventions(
                InterventionPolicy(
                    {"adjust_data_weights": InterventionRule(max_calls=1, cooldown_steps=0)}
                )
            )
        )

        def write_source_weights(weights: dict[str, float]) -> None:
            source_weights.clear()
            source_weights.update(weights)

        def extract_work_unit(context) -> WorkUnit:
            trainer = context.native_event["trainer"]
            sampler = trainer.live_source_sampler
            consumed_batches = len(sampler.consumed_sources)
            batch_delta = consumed_batches - work_unit_batches_seen[0]
            work_unit_batches_seen[0] = consumed_batches
            return WorkUnit(
                count=batch_delta * sampler.batch_size,
                name="images",
                scope="global",
            )

        class _WeightedDetectionTrainer(DetectionTrainer):
            def get_dataloader(self, dataset_path, batch_size=16, rank=0, mode="train"):
                loader = super().get_dataloader(dataset_path, batch_size=batch_size, rank=rank, mode=mode)
                if mode != "train":
                    return loader
                self.live_source_sampler = _LiveSourceBatchSampler(loader.dataset, source_weights)
                return build_dataloader(
                    loader.dataset,
                    batch=batch_size,
                    workers=0,
                    shuffle=False,
                    rank=rank,
                    batch_sampler=self.live_source_sampler,
                )

        if mode in {"observe", "agent"}:
            if mode == "agent":
                experiment.agent(_MoveToHardSourceAgent())
            callback = build_yolo_adapter(
                experiment.bridge(),
                work_unit_extractor=extract_work_unit,
                control_bindings={
                    "adjust_data_weights": DataWeightsBinding(
                        read=lambda: source_weights,
                        write=write_source_weights,
                        target="ultralytics.train_loader.batch_sampler.source_weights",
                    )
                },
            )
            attach_yolo_callbacks(model, callback)
        elif mode == "native_reference":
            model.add_callback("on_fit_epoch_end", _ManualNativeWeights(source_weights))

        def record_training_batch(trainer) -> None:
            image_paths = trainer.batch.get("im_file")
            if not isinstance(image_paths, list):
                raise AssertionError("Ultralytics training batch did not expose im_file paths")
            source_batches.append(
                tuple(Path(path).stem.split("_", maxsplit=1)[0] for path in image_paths)
            )

        def record_training_loss(trainer) -> None:
            loss = getattr(trainer, "tloss", None)
            if isinstance(loss, Mapping):
                losses.append({
                    str(name): float(torch.as_tensor(value).detach().float().mean().cpu())
                    for name, value in loss.items()
                })
            elif loss is not None:
                losses.append(float(torch.as_tensor(loss).detach().float().mean().cpu()))

        def count_optimizer_steps(trainer) -> None:
            register_hook = getattr(trainer.optimizer, "register_step_post_hook", None)
            if not callable(register_hook):
                raise AssertionError("Ultralytics optimizer does not expose step post-hooks")
            register_hook(lambda *_args, **_kwargs: optimizer_steps.append(len(optimizer_steps) + 1))

        model.add_callback("on_train_batch_start", record_training_batch)
        model.add_callback("on_train_batch_end", record_training_loss)
        model.add_callback("on_train_start", count_optimizer_steps)
        model.train(
            trainer=_WeightedDetectionTrainer,
            data=str(data_config),
            epochs=epochs,
            imgsz=64,
            batch=batch_size,
            device="cpu",
            project=str(tmp_path / f"runs-{mode}"),
            name="train",
            exist_ok=True,
            verbose=False,
            workers=0,
            plots=False,
            save=False,
            val=True,
            pretrained=False,
            optimizer="SGD",
            lr0=0.01,
            lrf=1.0,
            momentum=0.9,
            augment=False,
            mosaic=0.0,
            fliplr=0.0,
            flipud=0.0,
            translate=0.0,
            scale=0.0,
            hsv_h=0.0,
            hsv_s=0.0,
            hsv_v=0.0,
            seed=991,
            deterministic=True,
            amp=False,
            warmup_epochs=0,
            close_mosaic=0,
        )
        if len(optimizer_steps) != len(source_batches) or len(source_batches) != epochs:
            raise AssertionError(
                f"expected one sampled batch/update per epoch; got {len(source_batches)} batches "
                f"and {len(optimizer_steps)} optimizer updates"
            )
        expected = expected_sources if mode in {"agent", "native_reference"} else [("easy", "easy")] * epochs
        if source_batches != expected:
            raise AssertionError(f"{mode} consumed unexpected YOLO sources: {source_batches}")
        if callback is not None:
            assert callback.adapter.bridge.state.step == epochs
            assert callback.adapter.bridge.state.history["data.work_units"] == [
                (1, 2.0), (2, 2.0)
            ]
        sampler = model.trainer.train_loader.batch_sampler.sampler
        return BackendTrainingEvidence(
            model_state={name: value.detach().clone() for name, value in model.model.state_dict().items()},
            optimizer_state=deepcopy(model.trainer.optimizer.state_dict()),
            trajectory={"training_loss": losses, "source_batches": source_batches},
            updates=len(optimizer_steps),
            controls={"adjust_data_weights": sampler.consumed_weights},
        )

    probe_weights = dict(initial_weights)

    def write_probe_weights(weights: dict[str, float]) -> None:
        probe_weights.clear()
        probe_weights.update(weights)

    probe = (
        Experiment("ultralytics-data-weight-contract")
        .artifacts(tmp_path / "contract-probe")
        .goal(primary_metric="map50", direction="max", max_steps=epochs)
        .foreign_adapter(
            control_bindings={
                "adjust_data_weights": DataWeightsBinding(
                    read=lambda: probe_weights,
                    write=write_probe_weights,
                    target="ultralytics.train_loader.batch_sampler.source_weights",
                )
            }
        )
    )
    capabilities = probe.capabilities()
    probe.finish(status="stopped")

    def _scenario(mode: str):
        def _run_case() -> BackendTrainingEvidence:
            evidence = _run(mode)
            runs[mode] = evidence
            return evidence

        return _run_case

    def _values_equal(left, right) -> bool:
        if torch.is_tensor(left) and torch.is_tensor(right):
            return bool(torch.allclose(left, right, rtol=1e-6, atol=1e-7))
        if isinstance(left, Mapping) and isinstance(right, Mapping):
            return left.keys() == right.keys() and all(
                _values_equal(left[key], right[key]) for key in left
            )
        if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
            return len(left) == len(right) and all(
                _values_equal(a, b) for a, b in zip(left, right, strict=True)
            )
        if isinstance(left, float) and isinstance(right, float):
            return abs(left - right) <= 1e-8
        return left == right

    assert_backend_update_contract(
        capabilities,
        action="adjust_data_weights",
        expected_control=expected_controls,
        native_baseline=_scenario("baseline"),
        observe_only=_scenario("observe"),
        native_reference=_scenario("native_reference"),
        agent_controlled=_scenario("agent"),
        values_equal=_values_equal,
    )
    assert runs["agent"].trajectory["source_batches"] == expected_sources
    assert runs["agent"].controls["adjust_data_weights"] == expected_controls


@pytest.mark.skipif(
    __import__("importlib").util.find_spec("ultralytics") is None
    or __import__("importlib").util.find_spec("torch") is None,
    reason="ultralytics or torch not installed",
)
def test_real_ultralytics_yolo_prefetch_resets_after_governed_source_weight_write(
    tmp_path: Path,
) -> None:
    """Verify a governed epoch-boundary write replaces YOLO's prefetched batches."""
    import torch
    from torch.utils.data import TensorDataset
    from ultralytics.data.build import InfiniteDataLoader, seed_worker

    initial_weights = {"easy": 1.0, "hard": 0.0}
    controlled_weights = {"easy": 0.0, "hard": 1.0}

    class _SourceBatchSampler:
        def __init__(self) -> None:
            self.source_indices = {"easy": [0, 1], "hard": [2, 3]}
            self.positions = dict.fromkeys(self.source_indices, 0)
            self.source_weights = dict(initial_weights)
            self.batch_count = 2
            self.batch_size = 2
            self.generator = torch.Generator().manual_seed(8123)
            self.consumed_weights: list[dict[str, float]] = []

        def __iter__(self):
            sources = tuple(self.source_indices)
            for _ in range(self.batch_count):
                weights = dict(self.source_weights)
                probabilities = torch.tensor([weights[source] for source in sources], dtype=torch.float64)
                selected = int(torch.multinomial(probabilities, 1, generator=self.generator).item())
                source = sources[selected]
                indices = self.source_indices[source]
                batch_indices = [
                    indices[self.positions[source] % len(indices)]
                    for _ in range(self.batch_size)
                ]
                self.positions[source] += self.batch_size
                self.consumed_weights.append(weights)
                yield batch_indices

        def __len__(self) -> int:
            return self.batch_count

    sampler = _SourceBatchSampler()
    dataset = TensorDataset(torch.tensor([0, 0, 1, 1], dtype=torch.int64))
    # Use the actual Ultralytics loader class with spawn workers. build_dataloader
    # does not currently expose multiprocessing_context.
    loader = InfiniteDataLoader(
        dataset=dataset,
        batch_sampler=sampler,
        num_workers=2,
        pin_memory=False,
        worker_init_fn=seed_worker,
        multiprocessing_context="spawn",
    )
    assert loader.num_workers == 2, "test requires a real multi-worker YOLO loader"

    class _MoveToHardSourceAgent(BaseAgent):
        name = "ultralytics-prefetch-source-weight-agent"

        def decide(self, graph, state):
            if state.step == 1:
                return AgentDecision(
                    "adjust_data_weights",
                    "focus the next epoch on the hard-example source",
                    {"data_weights": controlled_weights},
                )
            return None

        def apply(self, graph, mutations, decision):
            mutations.set_data_weights(decision.payload["data_weights"])

    experiment = (
        Experiment("ultralytics-prefetch-data-weights")
        .artifacts(tmp_path / "artifacts")
        .optimizer("sgd", learning_rate=0.01)
        .goal(primary_metric="loss", direction="min", max_steps=2)
        .interventions(
            InterventionPolicy({"adjust_data_weights": InterventionRule(max_calls=1, cooldown_steps=0)})
        )
        .agent(_MoveToHardSourceAgent())
    )

    loader_resets: list[bool] = []

    def write_source_weights(weights: dict[str, float]) -> None:
        sampler.source_weights.clear()
        sampler.source_weights.update(weights)
        # The adapter observes at on_fit_epoch_end, when the current epoch is done.
        loader.reset()
        loader_resets.append(True)

    callback = build_yolo_adapter(
        experiment.bridge(),
        control_bindings={
            "adjust_data_weights": DataWeightsBinding(
                read=lambda: sampler.source_weights,
                write=write_source_weights,
                target="ultralytics.train_loader.batch_sampler.source_weights",
            )
        },
    )

    class _FakeYOLO:
        def __init__(self) -> None:
            self.hooks: dict[str, list] = {}

        def add_callback(self, name: str, fn: object) -> None:
            self.hooks.setdefault(name, []).append(fn)

        def fire(self, name: str, trainer: object) -> None:
            for fn in self.hooks.get(name, []):
                fn(trainer)

    yolo = _FakeYOLO()
    attach_yolo_callbacks(yolo, callback)
    trainer = SimpleNamespace(
        epoch=0,
        metrics={"loss": 1.0},
        train_loader=loader,
        optimizer=SimpleNamespace(param_groups=[{"lr": 0.01}]),
        start_epoch=0,
        stop=False,
        stop_training=False,
    )
    source_batches: list[tuple[str, ...]] = []
    source_names = {0: "easy", 1: "hard"}
    prefetched_before_agent_update = 0

    try:
        yolo.fire("on_train_start", trainer)
        for epoch in range(2):
            trainer.epoch = epoch
            yolo.fire("on_train_epoch_start", trainer)
            for batch in loader:
                source_batches.append(tuple(source_names[int(index)] for index in batch[0].tolist()))
            if epoch == 0:
                prefetched_before_agent_update = len(sampler.consumed_weights)
                assert prefetched_before_agent_update > 2, "worker prefetch should cross the epoch boundary"
            yolo.fire("on_fit_epoch_end", trainer)

        assert source_batches == [
            ("easy", "easy"),
            ("easy", "easy"),
            ("hard", "hard"),
            ("hard", "hard"),
        ]
        assert prefetched_before_agent_update > 2
        assert loader_resets == [True]
        assert sampler.consumed_weights[-1] == controlled_weights
        assert callback.adapter.bridge.state.step == 2
        assert callback.adapter.bridge.intervention_tracker.counts == {"adjust_data_weights": 1}
    finally:
        loader.close()
        callback.adapter.finish(status="stopped")


@pytest.mark.skipif(
    __import__("importlib").util.find_spec("ultralytics") is None
    or __import__("importlib").util.find_spec("torch") is None,
    reason="ultralytics or torch not installed",
)
def test_real_ultralytics_yolo_native_checkpoint_resumes_matching_sidecar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Resume a real YOLO checkpoint with the sidecar LR decision made after its save."""
    import shutil

    monkeypatch.setenv("YOLO_CONFIG_DIR", str(tmp_path / "ultralytics-config"))
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path / "matplotlib-config"))
    monkeypatch.setenv("WANDB_MODE", "disabled")

    import torch
    from matplotlib import font_manager
    from PIL import Image, ImageDraw
    from ultralytics import YOLO  # type: ignore[import-not-found]
    from ultralytics.utils import LOGGER, USER_CONFIG_DIR  # type: ignore[import-not-found]

    USER_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(font_manager.findfont("DejaVu Sans"), USER_CONFIG_DIR / "Arial.ttf")
    LOGGER.setLevel("ERROR")

    initial_lr = 0.01
    controlled_lr = 0.0025
    checkpoint_step = 3
    final_step = 4
    experiment_name = "ultralytics-yolo-joint-resume"

    class _ResumeAwareAgent(BaseAgent):
        name = "ultralytics-native-resume-agent"

        def __init__(self) -> None:
            self.triggered = False
            self.observed_steps: list[int] = []
            self._set_checkpoint_config({"trigger_step": checkpoint_step, "learning_rate": controlled_lr})

        def observe(self, state) -> None:
            if not self.observed_steps or self.observed_steps[-1] != state.step:
                self.observed_steps.append(state.step)

        def decide(self, graph, state):
            if state.step == checkpoint_step and not self.triggered:
                return AgentDecision(
                    "adjust_learning_rate",
                    "govern the next YOLO epoch after the native epoch checkpoint was saved",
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
                raise ValueError("invalid Ultralytics resume-agent state")

        def load_checkpoint_state(self, state) -> None:
            self.validate_checkpoint_state(state)
            self.triggered = state["triggered"]
            self.observed_steps = list(state["observed_steps"])

    class _TrainingPreempted(RuntimeError):
        pass

    class _InterruptAfterNativeEpoch:
        def __call__(self, trainer) -> None:
            if int(getattr(trainer, "epoch", -1)) + 1 == checkpoint_step:
                raise _TrainingPreempted("simulate preemption after native and WeTrain checkpoint publication")

    data_root = tmp_path / "dataset"
    for split in ("train", "val"):
        image_dir = data_root / "images" / split
        label_dir = data_root / "labels" / split
        image_dir.mkdir(parents=True)
        label_dir.mkdir(parents=True)
        for index in range(2):
            image = Image.new("RGB", (64, 64), (20, 20, 20))
            draw = ImageDraw.Draw(image)
            draw.rectangle((20 + index, 20, 44 + index, 44), fill=(230, 80, 40))
            image.save(image_dir / f"{index}.jpg")
            (label_dir / f"{index}.txt").write_text("0 0.5 0.5 0.375 0.375\n", encoding="utf-8")
    data_config = data_root / "data.yaml"
    data_config.write_text(
        f"path: {data_root.as_posix()}\ntrain: images/train\nval: images/val\nnames:\n  0: object\n",
        encoding="utf-8",
    )

    def _experiment(artifact_dir: Path) -> Experiment:
        agent = _ResumeAwareAgent()
        return (
            Experiment(experiment_name)
            .artifacts(artifact_dir)
            .optimizer("sgd", learning_rate=initial_lr)
            .goal(primary_metric="map50", direction="max", max_steps=final_step)
            .interventions(
                InterventionPolicy.learning_rate(
                    max_calls=1,
                    cooldown_steps=0,
                    min_lr=1e-5,
                    max_lr=0.1,
                )
            )
            .agent(agent)
        )

    probe_optimizer = torch.optim.SGD(torch.nn.Linear(1, 1).parameters(), lr=initial_lr)
    probe = _experiment(tmp_path / "contract-probe").foreign_adapter(optimizer=probe_optimizer)
    capabilities = probe.capabilities()
    probe.finish()

    native_checkpoint_path: Path | None = None
    runs: dict[str, object] = {}

    def _run(mode: str):
        nonlocal native_checkpoint_path
        torch.manual_seed(731)
        if mode in {"resume", "native_reference"}:
            assert native_checkpoint_path is not None
            model = YOLO(str(native_checkpoint_path), verbose=False)
        else:
            model = YOLO("yolo26n.yaml", verbose=False)

        experiment = _experiment(tmp_path / "artifacts")
        callback = None
        if mode != "native_reference":
            callback = build_yolo_adapter(experiment.bridge())
            attach_yolo_callbacks(model, callback)
        if mode == "split":
            model.add_callback("on_fit_epoch_end", _InterruptAfterNativeEpoch())

        used_lrs: list[float] = []
        optimizer_steps: list[int] = []
        training_losses: list[list[float]] = []
        resume_observations: list[tuple[int, int, float | None]] = []

        def _apply_native_lr_reference(trainer) -> None:
            groups = trainer.optimizer.param_groups
            reference_lr = float(groups[0]["lr"])
            for group in groups:
                group["lr"] = controlled_lr * (float(group["lr"]) / reference_lr)
            scheduler = trainer.scheduler
            next_epoch = scheduler.last_epoch + 1
            scheduler.base_lrs[:] = [
                float(group["lr"]) / float(lr_lambda(next_epoch))
                for group, lr_lambda in zip(groups, scheduler.lr_lambdas, strict=True)
            ]

        def _record_resume_state(trainer) -> None:
            if mode in {"resume", "native_reference"}:
                resume_observations.append(
                    (
                        int(trainer.start_epoch),
                        callback.adapter.bridge.state.step if callback is not None else -1,
                        (
                            callback.adapter.current_learning_rate()
                            if callback is not None
                            else float(trainer.optimizer.param_groups[0]["lr"])
                        ),
                    )
                )

        def _count_optimizer_steps(trainer) -> None:
            register_hook = getattr(trainer.optimizer, "register_step_post_hook", None)
            if not callable(register_hook):
                raise AssertionError("Ultralytics optimizer does not expose step post-hooks")
            register_hook(lambda *_args, **_kwargs: optimizer_steps.append(len(optimizer_steps) + 1))

        def _record_lr(trainer) -> None:
            used_lrs.append(float(trainer.optimizer.param_groups[0]["lr"]))

        def _record_loss(trainer) -> None:
            loss = getattr(trainer, "tloss", None)
            if loss is not None:
                values = torch.as_tensor(loss).detach().float().cpu().reshape(-1).tolist()
                training_losses.append([float(value) for value in values])

        if mode == "native_reference":
            model.add_callback("on_train_start", _apply_native_lr_reference)
        model.add_callback("on_train_start", _record_resume_state)
        model.add_callback("on_train_start", _count_optimizer_steps)
        model.add_callback("on_train_batch_start", _record_lr)
        model.add_callback("on_train_batch_end", _record_loss)
        train_options = {
            "data": str(data_config),
            "epochs": final_step,
            "imgsz": 64,
            "batch": 2,
            "device": "cpu",
            "project": str(tmp_path / f"runs-{mode}"),
            "name": "train",
            "exist_ok": True,
            "verbose": False,
            "workers": 0,
            "plots": False,
            "save": True,
            "val": True,
            "pretrained": False,
            "optimizer": "SGD",
            "lr0": initial_lr,
            "lrf": 0.5,
            "momentum": 0.9,
            "augment": False,
            "mosaic": 0.0,
            "fliplr": 0.0,
            "flipud": 0.0,
            "translate": 0.0,
            "scale": 0.0,
            "hsv_h": 0.0,
            "hsv_s": 0.0,
            "hsv_v": 0.0,
            "seed": 731,
            "deterministic": True,
            "amp": False,
            "warmup_epochs": 0,
            "close_mosaic": 0,
        }
        try:
            if mode in {"resume", "native_reference"}:
                model.train(resume=True, **train_options)
            else:
                model.train(**train_options)
        except _TrainingPreempted:
            if mode != "split":
                raise
        trainer = model.trainer
        if len(optimizer_steps) != len(used_lrs):
            raise AssertionError(
                f"captured {len(used_lrs)} batch LR values for {len(optimizer_steps)} optimizer updates"
            )
        evidence = BackendTrainingEvidence(
            # This locally installed Ultralytics fork creates a lazy mixture-loss
            # buffer on resume even for the ordinary non-routed YOLO model used
            # here. It is not part of this model's trainable or evaluated state.
            model_state={
                name: value.detach().cpu().clone()
                for name, value in model.model.state_dict().items()
                if name != "_mixture_loss_ema_buf"
            },
            optimizer_state=deepcopy(trainer.optimizer.state_dict()),
            trajectory={"training_loss": training_losses},
            updates=len(optimizer_steps),
            controls={"adjust_learning_rate": used_lrs},
        )
        result = {
            "evidence": evidence,
            "agent": experiment.agents[0] if callback is not None else None,
            "callback": callback,
            "trainer": trainer,
            "resume_observations": resume_observations,
        }
        runs[mode] = result
        if mode == "split":
            saved_checkpoint_path = Path(trainer.last)
            assert saved_checkpoint_path.is_file()
            assert trainer.epoch + 1 == checkpoint_step
            native_checkpoint_path = saved_checkpoint_path.with_name("resume-source.pt")
            shutil.copy2(saved_checkpoint_path, native_checkpoint_path)
        return result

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

    def _interrupted_resumed() -> None:
        split = _run("split")
        sidecar = split["callback"].adapter.bridge.checkpoint_manager.load_step(checkpoint_step)
        assert sidecar is not None and sidecar["state"]["step"] == checkpoint_step
        assert sidecar["agent_state"]["entries"][0]["state"] == {
            "triggered": True,
            "observed_steps": [1, 2, 3],
        }
        native_payload = torch.load(native_checkpoint_path, map_location="cpu", weights_only=False)
        assert int(native_payload["epoch"]) + 1 == checkpoint_step
        resumed = _run("resume")
        native_reference = _run("native_reference")
        assert resumed["resume_observations"] == [(checkpoint_step, checkpoint_step, controlled_lr)]
        assert native_reference["resume_observations"] == [(checkpoint_step, -1, controlled_lr)]
        for field in ("model_state", "optimizer_state", "trajectory", "controls"):
            assert _values_equal(getattr(resumed["evidence"], field), getattr(native_reference["evidence"], field)), (
                f"Agent sidecar resume diverged from native resume with the same governed LR: {field}"
            )

    baseline = _run("baseline")
    _interrupted_resumed()

    split = runs["split"]
    resumed = runs["resume"]
    native_reference = runs["native_reference"]
    capabilities.require_complete_contract()
    assert baseline["evidence"].controls["adjust_learning_rate"] == [
        initial_lr,
        0.00875,
        0.0075,
        controlled_lr,
    ]
    assert baseline["evidence"].controls["adjust_learning_rate"] == (
        split["evidence"].controls["adjust_learning_rate"]
        + resumed["evidence"].controls["adjust_learning_rate"]
    )
    assert resumed["agent"].checkpoint_state() == baseline["agent"].checkpoint_state()
    assert resumed["callback"].adapter.bridge.intervention_tracker.to_dict() == (
        baseline["callback"].adapter.bridge.intervention_tracker.to_dict()
    )
    assert resumed["evidence"].controls["adjust_learning_rate"] == native_reference["evidence"].controls[
        "adjust_learning_rate"
    ]


@pytest.mark.skipif(
    __import__("importlib").util.find_spec("transformers") is None
    or __import__("importlib").util.find_spec("torch") is None
    or __import__("importlib").util.find_spec("accelerate") is None,
    reason="transformers, torch or accelerate not installed",
)
def test_hf_trainer_wetrain_callback_end_to_end(tmp_path: Path) -> None:
    import torch
    from torch import nn
    from torch.utils.data import Dataset
    from transformers import Trainer, TrainingArguments  # type: ignore[import-not-found]

    class _DS(Dataset):
        def __len__(self) -> int:
            return 16

        def __getitem__(self, idx: int):
            return {
                "input_ids": torch.randint(0, 20, (8,), dtype=torch.long),
                "attention_mask": torch.ones(8, dtype=torch.long),
                "labels": torch.tensor(idx % 2, dtype=torch.long),
            }

    class _Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = nn.Embedding(20, 8)
            self.fc = nn.Linear(8, 2)

        def forward(self, input_ids=None, attention_mask=None, labels=None, **kwargs):
            pooled = self.embed(input_ids).mean(dim=1)
            logits = self.fc(pooled)
            loss = None
            if labels is not None:
                loss = nn.functional.cross_entropy(logits, labels)
            return {"loss": loss, "logits": logits}

    exp = (
        Experiment("hf-e2e")
        .artifacts(tmp_path)
        .optimizer("adamw", learning_rate=1e-2)
        .goal(primary_metric="loss", direction="min", max_steps=6)
        .interventions(
            InterventionPolicy.learning_rate(max_calls=4, cooldown_steps=1, min_lr=1e-6, max_lr=1e-1)
        )
        .agent(AdaptiveLRAgent(patience=1, reduce_factor=0.5, min_delta=0.0))
    )
    callback = build_hf_trainer_callback(exp.bridge(), log_every=1)
    model = _Model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    callback.adapter.optimizer = optimizer
    args = TrainingArguments(
        output_dir=str(tmp_path / "hf-out"),
        max_steps=6,
        per_device_train_batch_size=4,
        logging_steps=1,
        learning_rate=1e-2,
        lr_scheduler_type="constant",
        report_to=[],
        save_strategy="no",
        remove_unused_columns=False,
        use_cpu=True,
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=_DS(),
        callbacks=[callback],
        optimizers=(optimizer, HoldLRScheduler(optimizer)),
    )
    trainer.train()
    assert callback.adapter.bridge.state.step >= 1
    assert callback.last_result is not None
    assert callback.adapter.optimizer is optimizer
    assert getattr(callback, "framework", "huggingface") == "huggingface"


@pytest.mark.skipif(
    __import__("importlib").util.find_spec("transformers") is None
    or __import__("importlib").util.find_spec("torch") is None
    or __import__("importlib").util.find_spec("accelerate") is None,
    reason="transformers, torch or accelerate not installed",
)
def test_real_hf_trainer_work_units_follow_token_count_logging_accumulation_and_prefetch(
    tmp_path: Path,
) -> None:
    """Count consumed tokens over log windows with gradient accumulation and loader prefetch."""
    import inspect

    import torch
    from torch import nn
    from torch.utils.data import Dataset
    from transformers import Trainer, TrainingArguments  # type: ignore[import-not-found]

    if "include_num_input_tokens_seen" not in inspect.signature(TrainingArguments).parameters:
        pytest.skip("this Transformers version does not expose input-token counters")

    class _DS(Dataset):
        def __len__(self) -> int:
            return 16

        def __getitem__(self, idx: int):
            valid_tokens = idx % 5 + 1
            input_ids = torch.zeros(5, dtype=torch.long)
            input_ids[:valid_tokens] = idx % 19 + 1
            attention_mask = torch.zeros(5, dtype=torch.long)
            attention_mask[:valid_tokens] = 1
            return {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "labels": torch.tensor(idx % 2, dtype=torch.long),
            }

    class _Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = nn.Embedding(20, 8)
            self.fc = nn.Linear(8, 2)

        def forward(self, input_ids=None, attention_mask=None, labels=None, **kwargs):
            mask = attention_mask.unsqueeze(-1).float()
            pooled = (self.embed(input_ids) * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
            logits = self.fc(pooled)
            loss = nn.functional.cross_entropy(logits, labels) if labels is not None else None
            return {"loss": loss, "logits": logits}

    observed: list[tuple[int, float, float]] = []
    last_total_tokens = [0.0]

    def extract_work(context):
        total_tokens = float(context.metrics["num_input_tokens_seen"])
        work_units = total_tokens - last_total_tokens[0]
        last_total_tokens[0] = total_tokens
        observed.append((context.step, total_tokens, work_units))
        return WorkUnit(count=work_units, name="tokens", scope="global")

    exp = (
        Experiment("hf-work-units-real")
        .artifacts(tmp_path / "bridge")
        .optimizer("sgd", learning_rate=1e-2)
        .goal(primary_metric="loss", direction="min", max_steps=4)
    )
    model = _Model()
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-2)
    callback = build_hf_trainer_callback(
        exp.bridge(),
        optimizer=optimizer,
        log_every=1,
        work_unit_extractor=extract_work,
    )
    args = TrainingArguments(
        output_dir=str(tmp_path / "hf-out-work-units"),
        max_steps=4,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=2,
        logging_strategy="steps",
        logging_steps=2,
        include_num_input_tokens_seen="non_padding",
        learning_rate=1e-2,
        lr_scheduler_type="constant",
        report_to=[],
        save_strategy="no",
        remove_unused_columns=False,
        use_cpu=True,
        dataloader_num_workers=2,
        seed=211,
        data_seed=211,
        disable_tqdm=True,
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=_DS(),
        callbacks=[callback],
        optimizers=(optimizer, HoldLRScheduler(optimizer)),
    )

    trainer.train()

    observed_work_units = [(step, work_units) for step, _total, work_units in observed]
    assert [step for step, _total, _work_units in observed] == [2, 4]
    assert observed[0][1] == observed[0][2]
    assert observed[0][2] > 0
    assert observed[1][2] > 0
    assert observed[1][1] == 46.0
    assert sum(work_units for _step, work_units in observed_work_units) == 46.0
    assert callback.adapter.bridge.state.history["data.work_units"] == observed_work_units
    assert callback.adapter.bridge.state.categorical_history["data.work_unit_name"] == [
        (2, "tokens"), (4, "tokens")
    ]
    assert callback.adapter.bridge.state.categorical_history["data.work_unit_scope"] == [
        (2, "global"), (4, "global")
    ]
    assert trainer.state.num_input_tokens_seen == 46


@pytest.mark.skipif(
    __import__("importlib").util.find_spec("transformers") is None
    or __import__("importlib").util.find_spec("torch") is None
    or __import__("importlib").util.find_spec("accelerate") is None,
    reason="transformers, torch or accelerate not installed",
)
def test_real_hf_validation_metric_lr_control_matches_native_reference(tmp_path: Path) -> None:
    """Drive a validation-goal LR write before the next real Trainer update."""
    import inspect

    import torch
    from torch import nn
    from torch.utils.data import Dataset
    from transformers import Trainer, TrainerCallback, TrainingArguments  # type: ignore[import-not-found]

    initial_lr = 0.08
    controlled_lr = 0.025
    max_steps = 4

    class _DS(Dataset):
        def __len__(self) -> int:
            return 8

        def __getitem__(self, idx: int):
            features = torch.tensor([float(idx) / 7.0, float(idx % 3) / 2.0])
            return {"features": features, "labels": torch.tensor(idx % 2, dtype=torch.long)}

    class _Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.classifier = nn.Linear(2, 2)

        def forward(self, features, labels=None):
            logits = self.classifier(features)
            loss = nn.functional.cross_entropy(logits, labels) if labels is not None else None
            return {"loss": loss, "logits": logits}

    class _ValidationLR(BaseAgent):
        name = "hf-validation-lr-reference"

        def decide(self, graph, state):
            if state.step == 2 and state.metric("eval_loss") is not None:
                return AgentDecision(
                    "adjust_learning_rate",
                    "verify validation-driven control before the next HF update",
                    {"learning_rate": controlled_lr},
                )
            return None

        def apply(self, graph, mutations, decision) -> None:
            mutations.set_learning_rate(decision.payload["learning_rate"])

    class _ManualNativeEvalLR(TrainerCallback):
        def __init__(self, optimizer) -> None:
            self.optimizer = optimizer

        def on_evaluate(self, args, state, control, metrics=None, **kwargs):
            if int(state.global_step) == 2:
                for group in self.optimizer.param_groups:
                    group["lr"] = controlled_lr
            return control

    def _run(mode: str):
        torch.manual_seed(641)
        model = _Model()
        optimizer = torch.optim.SGD(model.parameters(), lr=initial_lr)
        used_lrs: list[float] = []
        model.register_forward_pre_hook(
            lambda module, inputs: used_lrs.append(float(optimizer.param_groups[0]["lr"]))
            if model.training
            else None
        )
        experiment = (
            Experiment(f"hf-validation-{mode}")
            .artifacts(tmp_path / f"artifacts-{mode}")
            .optimizer("sgd", learning_rate=initial_lr)
            .goal(primary_metric="eval_loss", direction="min", max_steps=max_steps)
            .interventions(
                InterventionPolicy.learning_rate(
                    max_calls=1,
                    cooldown_steps=0,
                    min_lr=1e-5,
                    max_lr=0.2,
                )
            )
        )
        callbacks = []
        callback = None
        if mode in {"observe", "agent"}:
            if mode == "agent":
                experiment.agent(_ValidationLR())
            callback = build_hf_trainer_callback(experiment.bridge(), optimizer=optimizer, log_every=1)
            callbacks.append(callback)
        elif mode == "native_controlled":
            callbacks.append(_ManualNativeEvalLR(optimizer))

        strategy_name = (
            "eval_strategy"
            if "eval_strategy" in inspect.signature(TrainingArguments.__init__).parameters
            else "evaluation_strategy"
        )
        arguments = {
            "output_dir": str(tmp_path / f"trainer-{mode}"),
            "max_steps": max_steps,
            "per_device_train_batch_size": 2,
            "per_device_eval_batch_size": 2,
            "logging_strategy": "steps",
            "logging_steps": max_steps,
            "eval_steps": 2,
            "learning_rate": initial_lr,
            "lr_scheduler_type": "constant",
            "report_to": [],
            "save_strategy": "no",
            "remove_unused_columns": False,
            "use_cpu": True,
            "seed": 641,
            "data_seed": 641,
            "disable_tqdm": True,
            strategy_name: "steps",
        }
        trainer = Trainer(
            model=model,
            args=TrainingArguments(**arguments),
            train_dataset=_DS(),
            eval_dataset=_DS(),
            callbacks=callbacks,
            optimizers=(optimizer, HoldLRScheduler(optimizer)),
        )
        trainer.train()
        return model, used_lrs, callback

    baseline, baseline_lrs, _ = _run("baseline")
    observed, observed_lrs, observe_callback = _run("observe")
    assert baseline_lrs == observed_lrs == [initial_lr] * max_steps
    for expected, actual in zip(baseline.parameters(), observed.parameters(), strict=True):
        torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-7)
    assert observe_callback is not None
    assert observe_callback.adapter.bridge.state.step == max_steps
    assert observe_callback.adapter.bridge.state.metric("eval_loss") is not None

    controlled, controlled_lrs, agent_callback = _run("agent")
    native_reference, native_lrs, _ = _run("native_controlled")
    assert controlled_lrs == native_lrs == [initial_lr, initial_lr, controlled_lr, controlled_lr]
    for expected, actual in zip(native_reference.parameters(), controlled.parameters(), strict=True):
        torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-7)
    assert agent_callback is not None
    assert agent_callback.adapter.bridge.state.step == max_steps
    assert agent_callback.adapter.bridge.intervention_tracker.counts == {"adjust_learning_rate": 1}


@pytest.mark.skipif(
    __import__("importlib").util.find_spec("transformers") is None
    or __import__("importlib").util.find_spec("torch") is None
    or __import__("importlib").util.find_spec("accelerate") is None,
    reason="transformers, torch or accelerate not installed",
)
@pytest.mark.parametrize("device", ["cpu", "cuda"], ids=["cpu", "cuda"])
def test_real_hf_trainer_lr_intervention_matches_native_reference(tmp_path: Path, device: str) -> None:
    """Prove callback timing against actual Trainer CPU/CUDA optimizer updates."""
    import torch
    from torch import nn
    from torch.utils.data import Dataset
    from transformers import Trainer, TrainerCallback, TrainingArguments  # type: ignore[import-not-found]

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")

    initial_lr = 0.08
    controlled_lr = 0.025
    max_steps = 3

    class _DS(Dataset):
        def __len__(self) -> int:
            return 6

        def __getitem__(self, idx: int):
            features = torch.tensor([float(idx) / 5.0, float(idx % 3) / 2.0])
            label = torch.tensor(idx % 2, dtype=torch.long)
            return {"features": features, "labels": label}

    class _Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.classifier = nn.Linear(2, 2)

        def forward(self, features, labels=None):
            logits = self.classifier(features)
            loss = nn.functional.cross_entropy(logits, labels) if labels is not None else None
            return {"loss": loss, "logits": logits}

    class _OneStepLR(BaseAgent):
        name = "hf-native-update-reference"

        def decide(self, graph, state):
            if state.step == 1:
                return AgentDecision(
                    "adjust_learning_rate",
                    "verify the next real Hugging Face optimizer update",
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

    def _run(mode: str):
        torch.manual_seed(131)
        model = _Model()
        optimizer = torch.optim.SGD(model.parameters(), lr=initial_lr)
        learning_rates: list[float] = []
        training_losses: list[float] = []
        model.register_forward_pre_hook(
            lambda _module, _inputs: learning_rates.append(float(optimizer.param_groups[0]["lr"]))
        )

        def _record_loss(_module, _inputs, output) -> None:
            if isinstance(output, dict) and torch.is_tensor(output.get("loss")):
                training_losses.append(float(output["loss"].detach()))

        model.register_forward_hook(_record_loss)
        experiment = (
            Experiment(f"hf-native-{mode}")
            .artifacts(tmp_path / mode)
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
        )
        callback = None
        callbacks = []
        if mode == "agent":
            experiment.agent(_OneStepLR())
            callback = build_hf_trainer_callback(experiment.bridge(), optimizer=optimizer, log_every=1)
            callbacks.append(callback)
        elif mode == "observe":
            callback = build_hf_trainer_callback(experiment.bridge(), optimizer=optimizer, log_every=1)
            callbacks.append(callback)
        elif mode == "native_controlled":
            callbacks.append(_ManualNativeLR(optimizer))

        args = TrainingArguments(
            output_dir=str(tmp_path / f"hf-out-{mode}"),
            max_steps=max_steps,
            per_device_train_batch_size=2,
            logging_strategy="steps",
            logging_steps=1,
            learning_rate=initial_lr,
            lr_scheduler_type="constant",
            report_to=[],
            save_strategy="no",
            remove_unused_columns=False,
            use_cpu=device == "cpu",
            seed=131,
            data_seed=131,
            disable_tqdm=True,
        )
        trainer = Trainer(
            model=model,
            args=args,
            train_dataset=_DS(),
            callbacks=callbacks,
            optimizers=(optimizer, HoldLRScheduler(optimizer)),
        )
        trainer.train()
        evidence = BackendTrainingEvidence(
            model_state={name: value.detach().clone() for name, value in model.state_dict().items()},
            optimizer_state=deepcopy(optimizer.state_dict()),
            trajectory={"training_loss": training_losses},
            updates=len(learning_rates),
            controls={"adjust_learning_rate": learning_rates},
        )
        return model, evidence, callback

    probe_optimizer = torch.optim.SGD(_Model().parameters(), lr=initial_lr)
    probe = (
        Experiment("hf-contract-probe")
        .artifacts(tmp_path / "contract-probe")
        .optimizer("sgd", learning_rate=initial_lr)
        .goal(primary_metric="loss", direction="min", max_steps=max_steps)
        .interventions(InterventionPolicy.learning_rate(max_calls=1, cooldown_steps=0))
        .foreign_adapter(optimizer=probe_optimizer)
    )
    capabilities = probe.capabilities()
    probe.finish()

    runs = {}

    def _scenario(mode: str):
        def _run_case() -> BackendTrainingEvidence:
            result = _run(mode)
            runs[mode] = result
            return result[1]

        return _run_case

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

    assert_backend_update_contract(
        capabilities,
        action="adjust_learning_rate",
        expected_control=[initial_lr, controlled_lr, controlled_lr],
        native_baseline=_scenario("baseline"),
        observe_only=_scenario("observe"),
        native_reference=_scenario("native_controlled"),
        agent_controlled=_scenario("agent"),
        values_equal=_values_equal,
    )
    observe_callback = runs["observe"][2]
    agent_callback = runs["agent"][2]
    assert observe_callback.last_result is not None
    assert agent_callback.adapter.bridge.intervention_tracker.counts == {"adjust_learning_rate": 1}


@pytest.mark.skipif(
    __import__("importlib").util.find_spec("transformers") is None
    or __import__("importlib").util.find_spec("torch") is None
    or __import__("importlib").util.find_spec("accelerate") is None,
    reason="transformers, torch or accelerate not installed",
)
def test_real_hf_trainer_causal_lm_lr_intervention_matches_native_reference(tmp_path: Path) -> None:
    """Cross-check the shared control path on a real causal-LM Trainer workload."""
    import torch
    from torch import nn
    from torch.utils.data import Dataset
    from transformers import Trainer, TrainerCallback, TrainingArguments  # type: ignore[import-not-found]

    initial_lr = 0.08
    controlled_lr = 0.025
    max_steps = 3
    vocab_size = 17

    class _TokenSequences(Dataset):
        def __len__(self) -> int:
            return 6

        def __getitem__(self, index: int):
            tokens = (torch.arange(7, dtype=torch.long) + 3 * index) % vocab_size
            return {"input_ids": tokens, "labels": tokens.clone()}

    class _CausalLanguageModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.token_embedding = nn.Embedding(vocab_size, 12)
            self.position_embedding = nn.Embedding(16, 12)
            layer = nn.TransformerEncoderLayer(
                d_model=12,
                nhead=3,
                dim_feedforward=24,
                dropout=0.0,
                activation="gelu",
                batch_first=True,
            )
            self.decoder = nn.TransformerEncoder(layer, num_layers=1, enable_nested_tensor=False)
            self.lm_head = nn.Linear(12, vocab_size)

        def forward(self, input_ids, labels=None, **kwargs):
            positions = torch.arange(input_ids.shape[1], device=input_ids.device)
            hidden = self.token_embedding(input_ids) + self.position_embedding(positions)
            future_mask = torch.triu(
                torch.ones(input_ids.shape[1], input_ids.shape[1], dtype=torch.bool, device=input_ids.device),
                diagonal=1,
            )
            logits = self.lm_head(self.decoder(hidden, mask=future_mask))
            loss = None
            if labels is not None:
                loss = nn.functional.cross_entropy(
                    logits[:, :-1, :].reshape(-1, vocab_size),
                    labels[:, 1:].reshape(-1),
                )
            return {"loss": loss, "logits": logits}

    class _OneStepLR(BaseAgent):
        name = "hf-causal-lm-native-update-reference"

        def decide(self, graph, state):
            if state.step == 1:
                return AgentDecision(
                    "adjust_learning_rate",
                    "verify the governed update on a causal language model",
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

    def _run(mode: str):
        torch.manual_seed(731)
        model = _CausalLanguageModel()
        optimizer = torch.optim.SGD(model.parameters(), lr=initial_lr)
        used_lrs: list[float] = []
        model.register_forward_pre_hook(
            lambda _module, _inputs: used_lrs.append(float(optimizer.param_groups[0]["lr"]))
        )
        experiment = (
            Experiment(f"hf-causal-lm-{mode}")
            .artifacts(tmp_path / f"artifacts-{mode}")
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
        )
        callback = None
        callbacks = []
        if mode in {"agent", "observe"}:
            if mode == "agent":
                experiment.agent(_OneStepLR())
            callback = build_hf_trainer_callback(experiment.bridge(), optimizer=optimizer, log_every=1)
            callbacks.append(callback)
        elif mode == "native_controlled":
            callbacks.append(_ManualNativeLR(optimizer))

        args = TrainingArguments(
            output_dir=str(tmp_path / f"hf-causal-lm-out-{mode}"),
            max_steps=max_steps,
            per_device_train_batch_size=2,
            logging_strategy="steps",
            logging_steps=1,
            learning_rate=initial_lr,
            lr_scheduler_type="constant",
            report_to=[],
            save_strategy="no",
            remove_unused_columns=False,
            use_cpu=True,
            seed=731,
            data_seed=731,
            disable_tqdm=True,
        )
        trainer = Trainer(
            model=model,
            args=args,
            train_dataset=_TokenSequences(),
            callbacks=callbacks,
            optimizers=(optimizer, HoldLRScheduler(optimizer)),
        )
        trainer.train()
        return model, used_lrs, callback

    baseline, baseline_lrs, _ = _run("baseline")
    observed, observed_lrs, observe_callback = _run("observe")
    assert baseline_lrs == observed_lrs == [initial_lr] * max_steps
    for expected, actual in zip(baseline.parameters(), observed.parameters(), strict=True):
        torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-7)
    assert observe_callback.last_result is not None

    controlled, controlled_lrs, agent_callback = _run("agent")
    native_reference, native_lrs, _ = _run("native_controlled")
    assert controlled_lrs == native_lrs == [initial_lr, controlled_lr, controlled_lr]
    for expected, actual in zip(native_reference.parameters(), controlled.parameters(), strict=True):
        torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-7)
    assert any(
        not torch.equal(before, after)
        for before, after in zip(baseline.parameters(), controlled.parameters(), strict=True)
    )
    assert agent_callback.adapter.bridge.intervention_tracker.counts == {"adjust_learning_rate": 1}


@pytest.mark.skipif(
    __import__("importlib").util.find_spec("transformers") is None
    or __import__("importlib").util.find_spec("torch") is None
    or __import__("importlib").util.find_spec("accelerate") is None,
    reason="transformers, torch or accelerate not installed",
)
def test_real_hf_native_checkpoint_resumes_wetrain_sidecar(tmp_path: Path) -> None:
    """Match a split native Trainer + WeTrain restore to uninterrupted CPU training."""
    import torch
    from torch import nn
    from torch.utils.data import Dataset
    from transformers import Trainer, TrainerCallback, TrainingArguments  # type: ignore[import-not-found]

    initial_lr = 0.08
    controlled_lr = 0.025
    max_steps = 4

    class _DS(Dataset):
        def __len__(self) -> int:
            return 8

        def __getitem__(self, idx: int):
            features = torch.tensor([float(idx) / 7.0, float(idx % 3) / 2.0])
            return {"features": features, "labels": torch.tensor(idx % 2, dtype=torch.long)}

    class _Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.classifier = nn.Linear(2, 2)

        def forward(self, features, labels=None):
            logits = self.classifier(features)
            loss = nn.functional.cross_entropy(logits, labels) if labels is not None else None
            return {"loss": loss, "logits": logits}

    class _ResumeAwareAgent(BaseAgent):
        name = "hf-native-resume-agent"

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
                    "resume the governed LR decision from the native Trainer step",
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
                raise ValueError("invalid HF resume-agent state")

        def load_checkpoint_state(self, state) -> None:
            self.validate_checkpoint_state(state)
            self.triggered = state["triggered"]
            self.observed_steps = list(state["observed_steps"])

    class _StopAtStep(TrainerCallback):
        def on_step_end(self, args, state, control, **kwargs):
            if int(state.global_step) == 2:
                control.should_training_stop = True
            return control

    class _ObserveResumeStart(TrainerCallback):
        def __init__(self, callback, agent) -> None:
            self.callback = callback
            self.agent = agent
            self.restored_context: list[tuple[int, int, tuple[int, ...]]] = []

        def on_train_begin(self, args, state, control, **kwargs):
            self.restored_context.append(
                (
                    int(state.global_step),
                    int(self.callback.adapter.bridge.state.step),
                    tuple(self.agent.observed_steps),
                )
            )

    def _make_trainer(run_name: str, artifact_dir: Path, output_dir: Path, *, stop_at_two: bool = False):
        torch.manual_seed(431)
        model = _Model()
        optimizer = torch.optim.SGD(model.parameters(), lr=initial_lr, momentum=0.9)
        consumed_lrs: list[float] = []
        model.register_forward_pre_hook(
            lambda _module, _inputs: consumed_lrs.append(float(optimizer.param_groups[0]["lr"]))
        )
        agent = _ResumeAwareAgent()
        experiment = (
            Experiment(run_name)
            .artifacts(artifact_dir)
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
        callback = build_hf_trainer_callback(experiment.bridge(), optimizer=optimizer, log_every=1)
        resume_observer = _ObserveResumeStart(callback, agent)
        args = TrainingArguments(
            output_dir=str(output_dir),
            max_steps=max_steps,
            per_device_train_batch_size=2,
            logging_strategy="steps",
            logging_steps=1,
            save_strategy="steps",
            save_steps=2,
            learning_rate=initial_lr,
            lr_scheduler_type="constant",
            report_to=[],
            remove_unused_columns=False,
            use_cpu=True,
            seed=431,
            data_seed=431,
            disable_tqdm=True,
        )
        callbacks = [callback, resume_observer, *([_StopAtStep()] if stop_at_two else [])]
        trainer = Trainer(
            model=model,
            args=args,
            train_dataset=_DS(),
            callbacks=callbacks,
            optimizers=(optimizer, HoldLRScheduler(optimizer)),
        )
        return trainer, model, optimizer, agent, callback, consumed_lrs, resume_observer

    probe_model = _Model()
    probe_optimizer = torch.optim.SGD(probe_model.parameters(), lr=initial_lr, momentum=0.9)
    probe = (
        Experiment("hf-native-joint-resume")
        .artifacts(tmp_path / "contract-probe")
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
        .agent(_ResumeAwareAgent())
        .foreign_adapter(optimizer=probe_optimizer)
    )
    capabilities = probe.capabilities()
    probe.finish(status="stopped")

    runs: dict[str, object] = {}

    def _training_evidence(trainer, model, optimizer, consumed_lrs) -> BackendTrainingEvidence:
        trajectory = [
            {"step": int(item["step"]), "loss": float(item["loss"])}
            for item in trainer.state.log_history
            if "step" in item and "loss" in item
        ]
        return BackendTrainingEvidence(
            model_state={name: value.detach().clone() for name, value in model.state_dict().items()},
            optimizer_state=deepcopy(optimizer.state_dict()),
            trajectory=trajectory,
            updates=int(trainer.state.global_step),
            controls={"adjust_learning_rate": list(consumed_lrs)},
        )

    def _run_uninterrupted() -> BackendRecoveryEvidence:
        trainer, model, optimizer, agent, callback, consumed_lrs, observer = _make_trainer(
            "hf-native-joint-resume",
            tmp_path / "baseline-artifacts",
            tmp_path / "baseline-output",
        )
        trainer.train()
        evidence = _training_evidence(trainer, model, optimizer, consumed_lrs)
        assert trainer.state.global_step == max_steps
        runs["baseline"] = (trainer, model, optimizer, agent, callback, consumed_lrs, observer)
        return BackendRecoveryEvidence(
            evidence,
            agent_state=agent.checkpoint_state(),
            governance_state=callback.adapter.bridge.intervention_tracker.to_dict(),
        )

    def _run_interrupted_resumed() -> BackendRecoveryEvidence:
        output_dir = tmp_path / "split-output"
        artifact_dir = tmp_path / "split-artifacts"
        split = _make_trainer(
            "hf-native-joint-resume", artifact_dir, output_dir, stop_at_two=True
        )
        split_trainer, _split_model, _split_optimizer, _split_agent, split_callback, split_lrs, _ = split
        split_trainer.train()
        assert split_trainer.state.global_step == 2
        sidecar = split_callback.adapter.bridge.checkpoint_manager.load_step(2)
        assert sidecar is not None
        assert sidecar["state"]["step"] == 2
        assert sidecar["agent_state"]["entries"][0]["state"] == {
            "triggered": False,
            "observed_steps": [1, 2],
        }

        resumed = _make_trainer("hf-native-joint-resume", artifact_dir, output_dir)
        resumed_trainer, resumed_model, resumed_optimizer, resumed_agent, resumed_callback, resumed_lrs, observer = (
            resumed
        )
        resumed_trainer.train(resume_from_checkpoint=str(output_dir / "checkpoint-2"))
        evidence = _training_evidence(
            resumed_trainer,
            resumed_model,
            resumed_optimizer,
            split_lrs + resumed_lrs,
        )
        runs["split"] = split
        runs["resumed"] = resumed
        native_loaded = observer.restored_context == [(2, 2, (1, 2))]
        sidecar_loaded = native_loaded and resumed_agent.checkpoint_state() == {
            "triggered": True,
            "observed_steps": [1, 2, 3, 4],
        }
        return BackendRecoveryEvidence(
            evidence,
            agent_state=resumed_agent.checkpoint_state(),
            governance_state=resumed_callback.adapter.bridge.intervention_tracker.to_dict(),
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
            return abs(left - right) <= 1e-8
        return left == right

    assert_backend_recovery_contract(
        capabilities,
        resumed_from_step=2,
        final_step=max_steps,
        uninterrupted=_run_uninterrupted,
        interrupted_resumed=_run_interrupted_resumed,
        values_equal=_values_equal,
    )

    baseline = runs["baseline"]
    resumed = runs["resumed"]
    assert baseline[0].state.global_step == resumed[0].state.global_step == max_steps
    assert baseline[5] == [initial_lr, initial_lr, initial_lr, controlled_lr]
    assert baseline[5] == runs["split"][5] + resumed[5]
    assert resumed[3].triggered
    assert resumed[4].adapter.bridge.intervention_tracker.counts == {"adjust_learning_rate": 1}


@pytest.mark.skipif(
    __import__("importlib").util.find_spec("transformers") is None
    or __import__("importlib").util.find_spec("torch") is None
    or __import__("importlib").util.find_spec("accelerate") is None,
    reason="transformers, torch or accelerate not installed",
)
def test_real_hf_trainer_agent_stop_matches_native_reference(tmp_path: Path) -> None:
    """Verify an Agent stop request reaches HF's loop at the exact native step."""
    import torch
    from torch import nn
    from torch.utils.data import Dataset
    from transformers import Trainer, TrainerCallback, TrainingArguments  # type: ignore[import-not-found]

    stop_step = 3
    max_steps = 6
    initial_lr = 0.04

    class _DS(Dataset):
        def __len__(self) -> int:
            return 8

        def __getitem__(self, idx: int):
            features = torch.tensor([float(idx) / 7.0, float(idx % 3) / 2.0])
            return {"features": features, "labels": torch.tensor(idx % 2, dtype=torch.long)}

    class _Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.classifier = nn.Linear(2, 2)

        def forward(self, features, labels=None):
            logits = self.classifier(features)
            loss = nn.functional.cross_entropy(logits, labels) if labels is not None else None
            return {"loss": loss, "logits": logits}

    class _StopAtStepAgent(BaseAgent):
        name = "hf-stop-at-native-step-agent"

        def decide(self, graph, state):
            if state.step == stop_step:
                return AgentDecision("stop_training", "stop at the configured native update")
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

    probe_model = _Model()
    probe_optimizer = torch.optim.SGD(probe_model.parameters(), lr=initial_lr, momentum=0.9)
    probe_adapter = (
        Experiment("hf-stop-contract-probe")
        .optimizer("sgd", learning_rate=initial_lr)
        .goal(primary_metric="loss", direction="min", max_steps=max_steps)
        .agent(_StopAtStepAgent())
        .foreign_adapter(optimizer=probe_optimizer)
    )
    capabilities = probe_adapter.capabilities()
    probe_adapter.finish(status="stopped")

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
            return abs(left - right) <= 1e-8
        return left == right

    def _run(*, agent_controlled: bool) -> BackendStopEvidence:
        torch.manual_seed(913)
        model = _Model()
        optimizer = torch.optim.SGD(model.parameters(), lr=initial_lr, momentum=0.9)
        consumed_lrs: list[float] = []
        model.register_forward_pre_hook(
            lambda _module, _inputs: consumed_lrs.append(float(optimizer.param_groups[0]["lr"]))
        )

        callbacks: list[TrainerCallback] = []
        callback = None
        if agent_controlled:
            experiment = (
                Experiment("hf-agent-stop-contract")
                .artifacts(tmp_path / "agent-artifacts")
                .optimizer("sgd", learning_rate=initial_lr)
                .goal(primary_metric="loss", direction="min", max_steps=max_steps)
                .agent(_StopAtStepAgent())
            )
            callback = build_hf_trainer_callback(experiment.bridge(), optimizer=optimizer, log_every=1)
            callbacks.append(callback)
        else:
            callbacks.append(_NativeStopAtStep())
        observer = _ObserveStopSignal()
        callbacks.append(observer)

        args = TrainingArguments(
            output_dir=str(tmp_path / ("agent-output" if agent_controlled else "native-output")),
            max_steps=max_steps,
            per_device_train_batch_size=2,
            logging_strategy="steps",
            logging_steps=1,
            learning_rate=initial_lr,
            lr_scheduler_type="constant",
            report_to=[],
            save_strategy="no",
            remove_unused_columns=False,
            use_cpu=True,
            seed=913,
            data_seed=913,
            disable_tqdm=True,
        )
        trainer = Trainer(
            model=model,
            args=args,
            train_dataset=_DS(),
            callbacks=callbacks,
            optimizers=(optimizer, HoldLRScheduler(optimizer)),
        )
        trainer.train()
        if callback is not None:
            assert callback.last_result is not None and callback.last_result.should_stop

        trajectory = [
            {"step": int(item["step"]), "loss": float(item["loss"])}
            for item in trainer.state.log_history
            if "step" in item and "loss" in item
        ]
        return BackendStopEvidence(
            BackendTrainingEvidence(
                model_state={name: value.detach().clone() for name, value in model.state_dict().items()},
                optimizer_state=deepcopy(optimizer.state_dict()),
                trajectory=trajectory,
                updates=int(trainer.state.global_step),
                controls={"learning_rate": consumed_lrs},
            ),
            stop_signal_steps=tuple(observer.signal_steps),
        )

    assert_backend_stop_contract(
        capabilities,
        expected_stop_step=stop_step,
        native_reference=lambda: _run(agent_controlled=False),
        agent_controlled=lambda: _run(agent_controlled=True),
        values_equal=_values_equal,
    )


@pytest.mark.skipif(
    __import__("importlib").util.find_spec("transformers") is None
    or __import__("importlib").util.find_spec("torch") is None
    or __import__("importlib").util.find_spec("accelerate") is None,
    reason="transformers, torch or accelerate not installed",
)
@pytest.mark.parametrize("device", ["cpu", "cuda"], ids=["cpu", "cuda"])
def test_real_hf_trainer_gradient_clip_binding_matches_native_reference(tmp_path: Path, device: str) -> None:
    """Verify a governed scalar binding changes HF's CPU/CUDA next-step clipping."""
    import torch
    from torch import nn
    from torch.utils.data import Dataset
    from transformers import Trainer, TrainerCallback, TrainingArguments  # type: ignore[import-not-found]

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")

    initial_lr = 0.08
    initial_clip_threshold = 1.0
    clip_threshold = 0.03
    max_steps = 3

    class _DS(Dataset):
        def __len__(self) -> int:
            return 6

        def __getitem__(self, idx: int):
            features = torch.tensor([float(idx) / 5.0, float(idx % 3) / 2.0])
            return {"features": features, "labels": torch.tensor(idx % 2, dtype=torch.long)}

    class _Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.classifier = nn.Linear(2, 2)

        def forward(self, features, labels=None):
            logits = self.classifier(features)
            loss = nn.functional.cross_entropy(logits, labels) if labels is not None else None
            return {"loss": loss, "logits": logits}

    class _ManualNativeClip(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            if int(getattr(state, "global_step", 0)) == 1:
                args.max_grad_norm = clip_threshold
            return control

    def _run(mode: str):
        torch.manual_seed(211)
        model = _Model()
        optimizer = torch.optim.SGD(model.parameters(), lr=initial_lr)
        experiment = (
            Experiment(f"hf-gradient-clip-{mode}")
            .artifacts(tmp_path / mode)
            .optimizer("sgd", learning_rate=initial_lr)
            .goal(primary_metric="loss", direction="min", max_steps=max_steps)
        )
        callback = None
        callbacks = []
        if mode in {"agent", "observe"}:
            if mode == "agent":
                experiment.interventions(
                    InterventionPolicy(
                        {
                            "adjust_max_grad_norm": InterventionRule(
                                max_calls=1,
                                cooldown_steps=0,
                                numeric_limits={
                                    "max_grad_norm": NumericLimit(min_value=0.0, max_value=1.0)
                                },
                            )
                        }
                    )
                ).agent(GradientClipAgent(max_norm=clip_threshold, trigger_norm=1e-5))
            callback = build_hf_trainer_callback(experiment.bridge(), optimizer=optimizer, log_every=1)
            if mode == "agent":
                def _native_args():
                    native_args = callback.adapter.trainer_args
                    if native_args is None:
                        raise RuntimeError("HF TrainingArguments are not bound yet")
                    return native_args

                callback.adapter.register_control_binding(
                    NativeControlBinding(
                        action="adjust_max_grad_norm",
                        read=lambda: _native_args().max_grad_norm,
                        write=lambda value: setattr(_native_args(), "max_grad_norm", value),
                        target="hf.TrainingArguments.max_grad_norm",
                    )
                )
            callbacks.append(callback)
        elif mode == "native_controlled":
            callbacks.append(_ManualNativeClip())

        args = TrainingArguments(
            output_dir=str(tmp_path / f"hf-clip-out-{mode}"),
            max_steps=max_steps,
            per_device_train_batch_size=2,
            logging_strategy="steps",
            logging_steps=1,
            learning_rate=initial_lr,
            lr_scheduler_type="constant",
            max_grad_norm=initial_clip_threshold,
            report_to=[],
            save_strategy="no",
            remove_unused_columns=False,
            use_cpu=device == "cpu",
            seed=211,
            data_seed=211,
            disable_tqdm=True,
        )
        consumed_thresholds: list[float] = []
        model.register_forward_pre_hook(
            lambda _module, _inputs: consumed_thresholds.append(float(args.max_grad_norm))
        )
        trainer = Trainer(
            model=model,
            args=args,
            train_dataset=_DS(),
            callbacks=callbacks,
            optimizers=(optimizer, HoldLRScheduler(optimizer)),
        )
        trainer.train()
        return model, consumed_thresholds, callback

    baseline, baseline_thresholds, _ = _run("baseline")
    observed, observed_thresholds, observe_callback = _run("observe")
    assert baseline_thresholds == observed_thresholds == [initial_clip_threshold] * max_steps
    for expected, actual in zip(baseline.parameters(), observed.parameters(), strict=True):
        torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-7)
    assert observe_callback.last_result is not None

    controlled, controlled_thresholds, agent_callback = _run("agent")
    native_reference, native_thresholds, _ = _run("native_controlled")
    expected_thresholds = [initial_clip_threshold, clip_threshold, clip_threshold]
    assert controlled_thresholds == native_thresholds == expected_thresholds
    for expected, actual in zip(native_reference.parameters(), controlled.parameters(), strict=True):
        torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-7)
    assert any(
        not torch.equal(before, after)
        for before, after in zip(baseline.parameters(), controlled.parameters(), strict=True)
    )
    assert agent_callback.adapter.bridge.intervention_tracker.counts == {"adjust_max_grad_norm": 1}
    assert agent_callback.adapter.applied[-1].target == "hf.TrainingArguments.max_grad_norm"


@pytest.mark.gpu
def test_foreign_lr_writeback_preserves_captured_cuda_graph_tensor(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    from torch import nn

    initial_lr = 0.1
    controlled_lr = 0.05

    class _SetLROnce(BaseAgent):
        name = "cuda-graph-tensor-lr-agent"

        def decide(self, graph, state):
            if state.step == 1:
                return AgentDecision(
                    "adjust_learning_rate",
                    "update the captured optimizer LR tensor before the next graph replay",
                    {"learning_rate": controlled_lr},
                )
            return None

        def apply(self, graph, mutations, decision):
            mutations.set_learning_rate(decision.payload["learning_rate"])

    def run(mode: str):
        torch.manual_seed(1907)
        model = nn.Linear(1, 1, bias=False, device="cuda")
        with torch.no_grad():
            model.weight.fill_(0.25)
        native_lr = torch.tensor(initial_lr, device="cuda")
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=native_lr,
            betas=(0.0, 0.0),
            capturable=True,
        )
        inputs = torch.ones(4, 1, device="cuda")

        warmup = torch.cuda.Stream()
        warmup.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(warmup):
            for _ in range(3):
                optimizer.zero_grad(set_to_none=True)
                model(inputs).sum().backward()
                optimizer.step()
        torch.cuda.current_stream().wait_stream(warmup)

        graph = torch.cuda.CUDAGraph()
        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.graph(graph):
            optimizer.zero_grad(set_to_none=True)
            captured_loss = model(inputs).sum()
            captured_loss.backward()
            optimizer.step()

        adapter = None
        if mode == "agent":
            experiment = (
                Experiment("cuda-graph-tensor-lr")
                .artifacts(tmp_path / mode)
                .optimizer("adam", learning_rate=initial_lr)
                .goal(primary_metric="loss", direction="min", max_steps=2)
                .interventions(
                    InterventionPolicy.learning_rate(
                        max_calls=1,
                        cooldown_steps=0,
                        min_lr=1e-5,
                        max_lr=0.2,
                    )
                )
                .agent(_SetLROnce())
            )
            adapter = experiment.foreign_adapter(optimizer=optimizer)

        consumed_lrs: list[float] = []
        losses: list[float] = []
        lr_identity_preserved = True
        for step in (1, 2):
            consumed_lrs.append(float(native_lr.item()))
            graph.replay()
            torch.cuda.synchronize()
            loss_value = float(captured_loss.detach().cpu())
            losses.append(loss_value)
            if mode == "native" and step == 1:
                native_lr.fill_(controlled_lr)
            elif adapter is not None:
                result = adapter.report_step({"loss": loss_value}, step=step)
                assert result.should_stop is (step == 2)
                lr_identity_preserved = lr_identity_preserved and (
                    optimizer.param_groups[0]["lr"] is native_lr
                )

        final = adapter.finish() if adapter is not None else None
        return model.weight.detach().cpu(), consumed_lrs, losses, lr_identity_preserved, final

    native, native_lrs, native_losses, _, _ = run("native")
    controlled, controlled_lrs, controlled_losses, identity_preserved, final = run("agent")

    assert native_lrs == pytest.approx([initial_lr, controlled_lr])
    assert controlled_lrs == pytest.approx([initial_lr, controlled_lr])
    assert native_losses == pytest.approx(controlled_losses, rel=1e-6, abs=1e-7)
    torch.testing.assert_close(controlled, native, rtol=1e-6, atol=1e-7)
    assert identity_preserved
    assert final is not None
    assert final.state.diagnostics["intervention_counts"]["adjust_learning_rate"] == 1
