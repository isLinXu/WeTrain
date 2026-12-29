from __future__ import annotations

import json

import pytest

torch = pytest.importorskip("torch")
from torch import nn  # noqa: E402
from torch.utils.data import DataLoader, TensorDataset  # noqa: E402

from wetrain import (  # noqa: E402
    TorchExecutionSpec,
    TorchExperiment,
    TorchLossCodecRegistry,
    build_loss_from_spec,
)


class WeightedSquaredLoss(nn.Module):
    def __init__(self, scale: float) -> None:
        super().__init__()
        self.scale = float(scale)
        self.register_buffer("weight", torch.tensor([self.scale], dtype=torch.float64))

    def forward(self, predictions, targets):
        return ((predictions - targets).square() * self.weight.to(predictions.dtype)).mean()


class TrainableWeightedLoss(nn.Module):
    def __init__(self, scale: float) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(float(scale)))

    def forward(self, predictions, targets):
        return (predictions - targets).square().mean() * self.scale


def encode_weighted_loss(loss_fn: nn.Module) -> dict[str, float]:
    assert type(loss_fn) is WeightedSquaredLoss
    return {"scale": loss_fn.scale}


def build_weighted_loss(config: dict[str, float]) -> nn.Module:
    return WeightedSquaredLoss(**config)


def weighted_loss_codecs() -> TorchLossCodecRegistry:
    return TorchLossCodecRegistry().register(
        "tests.weighted-squared-loss.v1",
        WeightedSquaredLoss,
        encode_config=encode_weighted_loss,
        build=build_weighted_loss,
    )


def experiment(loss_fn: nn.Module, tmp_path) -> TorchExperiment:
    inputs = torch.arange(8, dtype=torch.float32).reshape(4, 2) / 10
    targets = inputs * 0.5
    model = nn.Linear(2, 2)
    return (
        TorchExperiment("custom-loss-codec")
        .artifacts(tmp_path)
        .torch(
            model=model,
            optimizer=torch.optim.SGD(model.parameters(), lr=0.01),
            dataloader=DataLoader(TensorDataset(inputs, targets), batch_size=2),
            loss_fn=loss_fn,
            device="cpu",
        )
        .goal(primary_metric="loss", max_steps=1)
    )


def test_custom_loss_codec_roundtrips_json_configuration_and_state(tmp_path) -> None:
    original_loss = WeightedSquaredLoss(scale=2.5)
    original_loss.weight.fill_(3.25)  # The buffer state is distinct from constructor configuration.
    spec = experiment(original_loss, tmp_path).export_execution_spec(loss_codecs=weighted_loss_codecs())
    restored = TorchExecutionSpec.from_dict(json.loads(json.dumps(spec.to_dict())))

    with pytest.raises(ValueError, match="pass loss_codecs explicitly"):
        build_loss_from_spec(restored)
    rebuilt = build_loss_from_spec(restored, loss_codecs=weighted_loss_codecs())

    assert restored.loss.codec_id == "tests.weighted-squared-loss.v1"
    assert restored.loss.loss_type == f"{WeightedSquaredLoss.__module__}.{WeightedSquaredLoss.__qualname__}"
    assert restored.loss.init_kwargs == {"scale": 2.5}
    assert type(rebuilt) is WeightedSquaredLoss
    assert rebuilt.scale == 2.5
    assert rebuilt.weight.dtype == torch.float64
    assert torch.equal(rebuilt.weight, original_loss.weight)
    predictions = torch.tensor([[1.0, 2.0]])
    targets = torch.zeros_like(predictions)
    assert torch.equal(rebuilt(predictions, targets), original_loss(predictions, targets))


def test_custom_loss_codec_rejects_wrong_identity_or_configuration(tmp_path) -> None:
    spec = experiment(WeightedSquaredLoss(scale=1.5), tmp_path).export_execution_spec(
        loss_codecs=weighted_loss_codecs()
    )
    wrong_registry = TorchLossCodecRegistry().register(
        "tests.weighted-squared-loss.v1",
        WeightedSquaredLoss,
        encode_config=encode_weighted_loss,
        build=lambda _config: WeightedSquaredLoss(scale=9.0),
    )

    with pytest.raises(ValueError, match="did not preserve its encoded configuration"):
        build_loss_from_spec(spec, loss_codecs=wrong_registry)

    wrong_type_registry = TorchLossCodecRegistry().register(
        "tests.weighted-squared-loss.v1",
        TrainableWeightedLoss,
        encode_config=lambda loss: {"scale": float(loss.scale.detach())},
        build=lambda config: TrainableWeightedLoss(**config),
    )
    with pytest.raises(ValueError, match="registered for"):
        build_loss_from_spec(spec, loss_codecs=wrong_type_registry)


def test_custom_loss_configuration_must_be_json_and_trainable_loss_is_rejected(tmp_path) -> None:
    invalid_codecs = TorchLossCodecRegistry().register(
        "tests.invalid-loss-config.v1",
        WeightedSquaredLoss,
        encode_config=lambda _loss: {"scale": object()},
        build=build_weighted_loss,
    )
    with pytest.raises(TypeError, match="non-JSON value"):
        experiment(WeightedSquaredLoss(scale=1.0), tmp_path).export_execution_spec(loss_codecs=invalid_codecs)

    trainable_codecs = TorchLossCodecRegistry().register(
        "tests.trainable-loss.v1",
        TrainableWeightedLoss,
        encode_config=lambda loss: {"scale": float(loss.scale.detach())},
        build=lambda config: TrainableWeightedLoss(**config),
    )
    with pytest.raises(ValueError, match="optimizer parameter ownership"):
        experiment(TrainableWeightedLoss(scale=1.0), tmp_path).export_execution_spec(loss_codecs=trainable_codecs)


def test_worker_subset_checks_only_required_loss_codecs() -> None:
    codecs = weighted_loss_codecs().register(
        "tests.unused-local-loss.v1",
        TrainableWeightedLoss,
        encode_config=lambda loss: {"scale": float(loss.scale.detach())},
        build=lambda config: TrainableWeightedLoss(**config),
    )

    assert codecs.worker_subset({"tests.weighted-squared-loss.v1"}).codec_ids == {
        "tests.weighted-squared-loss.v1"
    }
    with pytest.raises(ValueError, match="spawn-picklable"):
        codecs.worker_subset({"tests.unused-local-loss.v1"})
