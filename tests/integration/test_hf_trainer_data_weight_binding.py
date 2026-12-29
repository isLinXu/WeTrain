from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from math import isclose
from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from torch import nn
from torch.utils.data import Dataset, Sampler
from transformers import Trainer, TrainerCallback, TrainingArguments

from wetrain import (
    AgentDecision,
    BaseAgent,
    DataWeightsBinding,
    Experiment,
    InterventionPolicy,
    InterventionRule,
)
from wetrain.integrations import HoldLRScheduler, build_hf_trainer_callback
from wetrain.testing import BackendTrainingEvidence, assert_backend_update_contract

pytestmark = [pytest.mark.integration, pytest.mark.torch]


def test_real_hf_trainer_consumes_governed_data_weights_after_prefetch(tmp_path: Path) -> None:
    """Verify governed weights reach the HF sampler after its one-batch prefetch."""
    initial_lr = 0.04
    max_steps = 3
    initial_weights = {"easy": 1.0, "hard": 0.0}
    controlled_weights = {"easy": 0.0, "hard": 1.0}

    class _SourceDataset(Dataset):
        source_ids = {"easy": (0, 1, 2, 3), "hard": (4, 5, 6, 7)}

        def __len__(self) -> int:
            return sum(map(len, self.source_ids.values()))

        def __getitem__(self, index: int):
            source = 0 if index < 4 else 1
            feature = torch.tensor([float(source), float(index % 2)])
            return {
                "features": feature,
                "labels": torch.tensor(source, dtype=torch.long),
                "source_ids": torch.tensor(source, dtype=torch.long),
            }

    class _LiveSourceSampler(Sampler[int]):
        def __init__(self, source_weights: dict[str, float]) -> None:
            self.source_weights = source_weights
            self.indices = _SourceDataset.source_ids
            self.position = {source: 0 for source in self.indices}
            self.consumed_weights: list[dict[str, float]] = []
            self.consumed_sources: list[str] = []

        def __iter__(self):
            sources = tuple(self.indices)
            for _ in range(max_steps):
                weights = dict(self.source_weights)
                probabilities = torch.tensor([weights[source] for source in sources], dtype=torch.float64)
                selected = int(torch.multinomial(probabilities, num_samples=1).item())
                source = sources[selected]
                source_indices = self.indices[source]
                index = source_indices[self.position[source] % len(source_indices)]
                self.position[source] += 1
                self.consumed_weights.append(weights)
                self.consumed_sources.append(source)
                yield index

        def __len__(self) -> int:
            return max_steps

    class _Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.classifier = nn.Linear(2, 2)
            self.training_losses: list[float] = []
            self.consumed_source_ids: list[int] = []

        def forward(self, features, labels=None, source_ids=None, **kwargs):
            logits = self.classifier(features)
            if source_ids is not None:
                self.consumed_source_ids.extend(int(item) for item in source_ids.detach().cpu().tolist())
            loss = nn.functional.cross_entropy(logits, labels) if labels is not None else None
            if self.training and loss is not None:
                self.training_losses.append(float(loss.detach()))
            return {"loss": loss, "logits": logits}

    class _MoveToHardSourceAgent(BaseAgent):
        name = "hf-move-to-hard-source"

        def decide(self, graph, state):
            if state.step == 1:
                return AgentDecision(
                    "adjust_data_weights",
                    "switch to the hard source after the prefetched Trainer batch",
                    {"data_weights": controlled_weights},
                )
            return None

        def apply(self, graph, mutations, decision):
            mutations.set_data_weights(decision.payload["data_weights"])

    class _ManualNativeWeights(TrainerCallback):
        def __init__(self, source_weights: dict[str, float]) -> None:
            self.source_weights = source_weights

        def on_log(self, args, state, control, logs=None, **kwargs):
            if int(getattr(state, "global_step", 0)) == 1:
                self.source_weights.clear()
                self.source_weights.update(controlled_weights)
            return control

    def _run(mode: str) -> BackendTrainingEvidence:
        torch.manual_seed(1701)
        model = _Model()
        optimizer = torch.optim.SGD(model.parameters(), lr=initial_lr, momentum=0.9)
        source_weights = dict(initial_weights)
        dataset = _SourceDataset()
        callback = None

        def write_source_weights(weights: dict[str, float]) -> None:
            source_weights.clear()
            source_weights.update(weights)

        class _LiveSamplerTrainer(Trainer):
            def _get_train_sampler(self, train_dataset=None):
                self.live_source_sampler = _LiveSourceSampler(source_weights)
                return self.live_source_sampler

        callbacks: list[Any] = []
        if mode == "agent_controlled":
            experiment = (
                Experiment(f"hf-data-weights-{mode}")
                .artifacts(tmp_path / mode)
                .optimizer("sgd", learning_rate=initial_lr)
                .goal(primary_metric="loss", direction="min", max_steps=max_steps)
                .interventions(
                    InterventionPolicy(
                        {"adjust_data_weights": InterventionRule(max_calls=1, cooldown_steps=0)}
                    )
                )
                .agent(_MoveToHardSourceAgent())
            )
            callback = build_hf_trainer_callback(
                experiment.bridge(),
                optimizer=optimizer,
                control_bindings={
                    "adjust_data_weights": DataWeightsBinding(
                        read=lambda: source_weights,
                        write=write_source_weights,
                        target="hf.trainer.live_source_sampler",
                    )
                },
            )
            callbacks.append(callback)
        elif mode == "observe_only":
            experiment = (
                Experiment(f"hf-data-weights-{mode}")
                .artifacts(tmp_path / mode)
                .optimizer("sgd", learning_rate=initial_lr)
                .goal(primary_metric="loss", direction="min", max_steps=max_steps)
            )
            callback = build_hf_trainer_callback(
                experiment.bridge(),
                optimizer=optimizer,
                control_bindings={
                    "adjust_data_weights": DataWeightsBinding(
                        read=lambda: source_weights,
                        write=write_source_weights,
                        target="hf.trainer.live_source_sampler",
                    )
                },
            )
            callbacks.append(callback)
        elif mode == "native_reference":
            callbacks.append(_ManualNativeWeights(source_weights))

        args = TrainingArguments(
            output_dir=str(tmp_path / f"output-{mode}"),
            max_steps=max_steps,
            per_device_train_batch_size=1,
            dataloader_num_workers=0,
            logging_strategy="steps",
            logging_steps=1,
            learning_rate=initial_lr,
            lr_scheduler_type="constant",
            report_to=[],
            save_strategy="no",
            remove_unused_columns=False,
            use_cpu=True,
            seed=1701,
            data_seed=1701,
            disable_tqdm=True,
        )
        trainer = _LiveSamplerTrainer(
            model=model,
            args=args,
            train_dataset=dataset,
            callbacks=callbacks,
            optimizers=(optimizer, HoldLRScheduler(optimizer)),
        )
        trainer.train()
        if callback is not None:
            assert callback.adapter.bridge.state.step == max_steps

        sampler = trainer.live_source_sampler
        expected_sources = [0, 0, 1] if mode in {"agent_controlled", "native_reference"} else [0, 0, 0]
        assert model.consumed_source_ids == expected_sources
        return BackendTrainingEvidence(
            model_state={name: value.detach().clone() for name, value in model.state_dict().items()},
            optimizer_state=deepcopy(optimizer.state_dict()),
            trajectory={"loss": model.training_losses, "source_ids": model.consumed_source_ids},
            updates=len(model.consumed_source_ids),
            controls={"adjust_data_weights": sampler.consumed_weights},
        )

    probe_native = dict(initial_weights)
    probe_experiment = (
        Experiment("hf-data-weights-probe")
        .artifacts(tmp_path / "probe")
        .optimizer("sgd", learning_rate=initial_lr)
        .goal(primary_metric="loss", direction="min", max_steps=max_steps)
    )
    def write_probe_weights(weights: dict[str, float]) -> None:
        probe_native.clear()
        probe_native.update(weights)

    probe = probe_experiment.foreign_adapter(
        control_bindings={
            "adjust_data_weights": DataWeightsBinding(
                read=lambda: probe_native,
                write=write_probe_weights,
                target="hf.trainer.live_source_sampler",
            )
        }
    )
    capabilities = probe.capabilities()
    probe.finish(status="stopped")

    runs: dict[str, BackendTrainingEvidence] = {}

    def scenario(mode: str):
        def run() -> BackendTrainingEvidence:
            evidence = _run(mode)
            runs[mode] = evidence
            return evidence

        return run

    def values_equal(left, right) -> bool:
        if torch.is_tensor(left) and torch.is_tensor(right):
            return bool(torch.allclose(left, right, rtol=1e-6, atol=1e-7))
        if isinstance(left, Mapping) and isinstance(right, Mapping):
            return left.keys() == right.keys() and all(values_equal(left[key], right[key]) for key in left)
        if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
            return len(left) == len(right) and all(
                values_equal(a, b) for a, b in zip(left, right, strict=True)
            )
        if isinstance(left, float) and isinstance(right, float):
            return isclose(left, right, rel_tol=1e-7, abs_tol=1e-9)
        return left == right

    assert_backend_update_contract(
        capabilities,
        action="adjust_data_weights",
        # Accelerate's DataLoaderShard reads one batch ahead before on_log runs.
        expected_control=[initial_weights, initial_weights, controlled_weights],
        native_baseline=scenario("native_baseline"),
        observe_only=scenario("observe_only"),
        native_reference=scenario("native_reference"),
        agent_controlled=scenario("agent_controlled"),
        values_equal=values_equal,
    )
    assert runs["agent_controlled"].trajectory["source_ids"] == [0, 0, 1]
