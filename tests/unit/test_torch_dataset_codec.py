from __future__ import annotations

import json

import pytest

torch = pytest.importorskip("torch")
from torch import nn  # noqa: E402
from torch.utils.data import BatchSampler, DataLoader, Dataset, IterableDataset, SequentialSampler, TensorDataset  # noqa: E402

from wetrain import (  # noqa: E402
    TorchDatasetCodecRegistry,
    TorchExecutionSpec,
    TorchExperiment,
    build_components_from_spec,
    build_dataloader_from_spec,
)
from wetrain.ops.spec_runner import run_spec  # noqa: E402


class GeneratedRegressionDataset(Dataset):
    def __init__(self, count: int, slope: float, intercept: float) -> None:
        self.count = int(count)
        self.slope = float(slope)
        self.intercept = float(intercept)

    def __len__(self) -> int:
        return self.count

    def __getitem__(self, index: int):
        value = torch.tensor([index / max(1, self.count)], dtype=torch.float32)
        return value, (value * self.slope) + self.intercept


class AlternateRegressionDataset(GeneratedRegressionDataset):
    pass


class StreamRegressionDataset(IterableDataset):
    def __iter__(self):
        yield torch.zeros(1), torch.zeros(1)


def encode_generated_dataset(dataset: Dataset) -> dict[str, int | float]:
    assert type(dataset) is GeneratedRegressionDataset
    return {
        "count": dataset.count,
        "slope": dataset.slope,
        "intercept": dataset.intercept,
    }


def build_generated_dataset(config: dict[str, int | float]) -> Dataset:
    return GeneratedRegressionDataset(**config)


def build_drifted_dataset(config: dict[str, int | float]) -> Dataset:
    return GeneratedRegressionDataset(count=int(config["count"]) + 1, slope=config["slope"], intercept=config["intercept"])


def generated_dataset_codecs() -> TorchDatasetCodecRegistry:
    return TorchDatasetCodecRegistry().register(
        "tests.generated-regression-dataset.v1",
        GeneratedRegressionDataset,
        encode_config=encode_generated_dataset,
        build=build_generated_dataset,
    )


def experiment(dataset: Dataset, tmp_path, **loader_options) -> TorchExperiment:
    model = nn.Linear(1, 1)
    return (
        TorchExperiment("custom-dataset-codec")
        .artifacts(tmp_path)
        .torch(
            model=model,
            optimizer=torch.optim.SGD(model.parameters(), lr=0.01),
            dataloader=DataLoader(dataset, batch_size=2, shuffle=False, **loader_options),
            loss_fn=nn.MSELoss(),
            device="cpu",
        )
        .goal(primary_metric="loss", max_steps=2)
    )


def test_custom_dataset_codec_roundtrips_config_without_embedding_samples(tmp_path) -> None:
    dataset = GeneratedRegressionDataset(count=8, slope=0.4, intercept=0.1)
    spec = experiment(dataset, tmp_path).export_execution_spec(dataset_codecs=generated_dataset_codecs())
    restored = TorchExecutionSpec.from_dict(json.loads(json.dumps(spec.to_dict())))

    assert restored.dataset.codec_id == "tests.generated-regression-dataset.v1"
    assert restored.dataset.codec_config == {"count": 8, "slope": 0.4, "intercept": 0.1}
    assert restored.dataset.tensors == {}
    assert restored.dataset.length == 8

    components = build_components_from_spec(restored, dataset_codecs=generated_dataset_codecs())
    inputs, targets = next(iter(components.dataloader))
    assert tuple(inputs.shape) == (2, 1)
    assert torch.allclose(targets, inputs * 0.4 + 0.1)
    result = run_spec(restored, dataset_codecs=generated_dataset_codecs())
    assert result.state.status in {"goal_reached", "max_steps_reached"}


def test_custom_dataset_requires_explicit_codec_and_rejects_configuration_drift(tmp_path) -> None:
    spec = experiment(GeneratedRegressionDataset(6, 0.5, 0.2), tmp_path).export_execution_spec(
        dataset_codecs=generated_dataset_codecs()
    )

    with pytest.raises(ValueError, match="pass dataset_codecs explicitly"):
        build_dataloader_from_spec(spec)

    wrong_registry = TorchDatasetCodecRegistry().register(
        "tests.generated-regression-dataset.v1",
        GeneratedRegressionDataset,
        encode_config=encode_generated_dataset,
        build=build_drifted_dataset,
    )
    with pytest.raises(ValueError, match="did not preserve its encoded configuration"):
        build_dataloader_from_spec(spec, dataset_codecs=wrong_registry)

    wrong_type_registry = TorchDatasetCodecRegistry().register(
        "tests.generated-regression-dataset.v1",
        AlternateRegressionDataset,
        encode_config=lambda dataset: {
            "count": dataset.count,
            "slope": dataset.slope,
            "intercept": dataset.intercept,
        },
        build=lambda config: AlternateRegressionDataset(**config),
    )
    with pytest.raises(ValueError, match="registered for"):
        build_dataloader_from_spec(spec, dataset_codecs=wrong_type_registry)


def test_custom_dataset_spec_rejects_length_drift_and_iterable_datasets(tmp_path) -> None:
    spec = experiment(GeneratedRegressionDataset(6, 0.5, 0.2), tmp_path).export_execution_spec(
        dataset_codecs=generated_dataset_codecs()
    )
    spec.dataset.length = 7
    with pytest.raises(ValueError, match="expects 7"):
        build_dataloader_from_spec(spec, dataset_codecs=generated_dataset_codecs())

    tensor_spec = experiment(
        TensorDataset(torch.ones(4, 1), torch.zeros(4, 1)),
        tmp_path,
    ).export_execution_spec()
    tensor_spec.dataset.tensors["ignored"] = {"dtype": "float32", "shape": [4, 1], "values": [[0.0]] * 4}
    with pytest.raises(ValueError, match="exactly 'inputs' and 'targets'"):
        build_dataloader_from_spec(tensor_spec)

    with pytest.raises(TypeError, match="do not support IterableDataset"):
        TorchDatasetCodecRegistry().register(
            "tests.stream-dataset.v1",
            StreamRegressionDataset,
            encode_config=lambda _dataset: {},
            build=lambda _config: StreamRegressionDataset(),
        )


def test_tensor_dataset_spec_remains_compatible_and_checks_batch_contract(tmp_path) -> None:
    base = experiment(TensorDataset(torch.ones(4, 1), torch.zeros(4, 1)), tmp_path)
    spec = base.export_execution_spec()

    assert spec.dataset.codec_id is None
    assert spec.dataset.dataset_type == "TensorDataset"
    assert spec.dataset.length == 4
    assert build_dataloader_from_spec(spec).dataset.__class__ is TensorDataset

    multi_tensor = experiment(
        TensorDataset(torch.ones(4, 1), torch.zeros(4, 1), torch.zeros(4, 1)),
        tmp_path,
    )
    with pytest.raises(ValueError, match=r"exactly \(inputs, targets\)"):
        multi_tensor.export_execution_spec()


def test_dataloader_runtime_options_roundtrip_and_opaque_hooks_fail_closed(tmp_path) -> None:
    dataset = GeneratedRegressionDataset(8, 0.5, 0.2)
    exp = experiment(
        dataset,
        tmp_path,
        num_workers=2,
        pin_memory=True,
        timeout=3.0,
        persistent_workers=True,
        prefetch_factor=4,
        in_order=False,
    )
    spec = exp.export_execution_spec(dataset_codecs=generated_dataset_codecs())
    restored_loader = build_dataloader_from_spec(spec, dataset_codecs=generated_dataset_codecs())

    assert restored_loader.num_workers == 2
    assert restored_loader.pin_memory is True
    assert restored_loader.timeout == 3.0
    assert restored_loader.persistent_workers is True
    assert restored_loader.prefetch_factor == 4
    assert restored_loader.in_order is False

    with pytest.raises(ValueError, match="custom collate_fn"):
        experiment(
            dataset,
            tmp_path,
            collate_fn=lambda batch: batch,
        ).export_execution_spec(dataset_codecs=generated_dataset_codecs())

    with pytest.raises(ValueError, match="worker_init_fn"):
        experiment(
            dataset,
            tmp_path,
            worker_init_fn=lambda _worker_id: None,
        ).export_execution_spec(dataset_codecs=generated_dataset_codecs())

    with pytest.raises(ValueError, match="generator state"):
        experiment(
            dataset,
            tmp_path,
            generator=torch.Generator().manual_seed(4),
        ).export_execution_spec(dataset_codecs=generated_dataset_codecs())

    batch_sampler_exp = TorchExperiment("custom-batch-sampler")
    model = nn.Linear(1, 1)
    batch_sampler_exp.torch(
        model=model,
        optimizer=torch.optim.SGD(model.parameters(), lr=0.01),
        dataloader=DataLoader(
            dataset,
            batch_sampler=BatchSampler(SequentialSampler(dataset), batch_size=2, drop_last=False),
        ),
        loss_fn=nn.MSELoss(),
    )
    with pytest.raises(ValueError, match="custom batch_sampler"):
        batch_sampler_exp.export_execution_spec(dataset_codecs=generated_dataset_codecs())


def test_worker_subset_checks_only_required_dataset_codecs() -> None:
    codecs = generated_dataset_codecs().register(
        "tests.unused-local-dataset.v1",
        AlternateRegressionDataset,
        encode_config=lambda dataset: {
            "count": dataset.count,
            "slope": dataset.slope,
            "intercept": dataset.intercept,
        },
        build=lambda config: AlternateRegressionDataset(**config),
    )

    assert codecs.worker_subset({"tests.generated-regression-dataset.v1"}).codec_ids == {
        "tests.generated-regression-dataset.v1"
    }
    with pytest.raises(ValueError, match="spawn-picklable"):
        codecs.worker_subset({"tests.unused-local-dataset.v1"})
