from __future__ import annotations

import json

import pytest

torch = pytest.importorskip("torch")
from torch import nn  # noqa: E402
from torch.utils.data import DataLoader, TensorDataset  # noqa: E402

from wetrain import (  # noqa: E402
    TorchExecutionSpec,
    TorchExperiment,
    TorchModelCodecRegistry,
    build_model_from_spec,
)
from wetrain.torch.torch_model_codec import required_model_codec_ids  # noqa: E402


class TinyCustomNetwork(nn.Module):
    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.encoder = nn.Linear(2, self.hidden_size)
        self.activation = nn.Tanh()
        self.head = nn.Linear(self.hidden_size, 1)

    def forward(self, inputs):
        return self.head(self.activation(self.encoder(inputs)))


def encode_tiny_network(model: nn.Module) -> dict[str, int]:
    assert type(model) is TinyCustomNetwork
    return {"hidden_size": model.hidden_size}


def build_tiny_network(config: dict[str, int]) -> nn.Module:
    return TinyCustomNetwork(**config)


def build_wrong_tiny_network(_config: dict[str, int]) -> nn.Module:
    return TinyCustomNetwork(hidden_size=7)


def registry() -> TorchModelCodecRegistry:
    return TorchModelCodecRegistry().register(
        "tests.tiny-custom-network.v1",
        TinyCustomNetwork,
        encode_config=encode_tiny_network,
        build=build_tiny_network,
    )


def experiment(model: nn.Module, tmp_path) -> TorchExperiment:
    inputs = torch.arange(12, dtype=torch.float32).reshape(6, 2) / 10
    targets = inputs[:, :1] * 0.5
    return (
        TorchExperiment("custom-model-codec")
        .artifacts(tmp_path)
        .torch(
            model=model,
            optimizer=torch.optim.SGD(model.parameters(), lr=0.01),
            dataloader=DataLoader(TensorDataset(inputs, targets), batch_size=2),
            loss_fn=nn.MSELoss(),
            device="cpu",
        )
        .goal(primary_metric="loss", max_steps=1)
    )


def test_custom_model_codec_roundtrips_json_and_model_state(tmp_path) -> None:
    torch.manual_seed(17)
    model = TinyCustomNetwork(hidden_size=4)
    spec = experiment(model, tmp_path).export_execution_spec(model_codecs=registry())
    restored_spec = TorchExecutionSpec.from_dict(json.loads(json.dumps(spec.to_dict())))

    rebuilt = build_model_from_spec(restored_spec, model_codecs=registry())

    assert restored_spec.model.codec_id == "tests.tiny-custom-network.v1"
    assert restored_spec.model.init_kwargs == {"hidden_size": 4}
    assert type(rebuilt) is TinyCustomNetwork
    assert required_model_codec_ids(restored_spec.model) == {"tests.tiny-custom-network.v1"}
    for name, value in model.state_dict().items():
        assert torch.equal(rebuilt.state_dict()[name], value), name


def test_custom_model_codec_must_be_explicit_and_rebuild_exact_config(tmp_path) -> None:
    spec = experiment(TinyCustomNetwork(hidden_size=3), tmp_path).export_execution_spec(model_codecs=registry())

    with pytest.raises(ValueError, match="pass model_codecs explicitly"):
        build_model_from_spec(spec)

    wrong_registry = TorchModelCodecRegistry().register(
        "tests.tiny-custom-network.v1",
        TinyCustomNetwork,
        encode_config=encode_tiny_network,
        build=build_wrong_tiny_network,
    )
    with pytest.raises(ValueError, match="did not preserve its encoded configuration"):
        build_model_from_spec(spec, model_codecs=wrong_registry)


def test_custom_model_codec_configuration_must_be_json_native(tmp_path) -> None:
    codecs = TorchModelCodecRegistry().register(
        "tests.invalid-config.v1",
        TinyCustomNetwork,
        encode_config=lambda _model: {"hidden_size": object()},
        build=build_tiny_network,
    )

    with pytest.raises(TypeError, match="non-JSON value"):
        experiment(TinyCustomNetwork(hidden_size=3), tmp_path).export_execution_spec(model_codecs=codecs)


def test_custom_model_codec_is_recursive_inside_sequential(tmp_path) -> None:
    model = nn.Sequential(TinyCustomNetwork(hidden_size=5), nn.ReLU())
    spec = experiment(model, tmp_path).export_execution_spec(model_codecs=registry())

    rebuilt = build_model_from_spec(spec, model_codecs=registry())

    assert type(rebuilt) is nn.Sequential
    assert type(rebuilt[0]) is TinyCustomNetwork
    assert torch.equal(rebuilt[0].head.weight, model[0].head.weight)
    assert required_model_codec_ids(spec.model) == {"tests.tiny-custom-network.v1"}


def test_worker_subset_checks_only_required_model_codecs() -> None:
    codecs = registry().register(
        "tests.unused-local-builder.v1",
        type("UnusedNetwork", (nn.Module,), {"forward": lambda self, inputs: inputs}),
        encode_config=lambda _model: {},
        build=lambda _config: nn.Identity(),
    )

    assert codecs.worker_subset({"tests.tiny-custom-network.v1"}).codec_ids == {
        "tests.tiny-custom-network.v1"
    }
    with pytest.raises(ValueError, match="spawn-picklable"):
        codecs.worker_subset({"tests.unused-local-builder.v1"})
