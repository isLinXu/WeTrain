from __future__ import annotations

import json

import pytest

torch = pytest.importorskip("torch")
from torch import nn  # noqa: E402
from torch.utils.data import DataLoader, TensorDataset  # noqa: E402

from wetrain import (  # noqa: E402
    TorchExecutionSpec,
    TorchExperiment,
    TorchOptimizerCodecRegistry,
    build_components_from_spec,
)
from wetrain.ops.spec_runner import build_optimizer_from_spec, run_spec  # noqa: E402


class ScaledSGD(torch.optim.SGD):
    def __init__(self, params, *, scale: float, **kwargs) -> None:
        self.scale = float(scale)
        super().__init__(params, **kwargs)

    def step(self, closure=None):
        original_lrs = [group["lr"] for group in self.param_groups]
        for group, learning_rate in zip(self.param_groups, original_lrs, strict=True):
            group["lr"] = learning_rate * self.scale
        try:
            return super().step(closure)
        finally:
            for group, learning_rate in zip(self.param_groups, original_lrs, strict=True):
                group["lr"] = learning_rate


class AlternateScaledSGD(ScaledSGD):
    pass


def encode_scaled_sgd(optimizer: ScaledSGD) -> dict[str, object]:
    return {
        "scale": optimizer.scale,
        "groups": [
            {
                "lr": float(group["lr"]),
                "momentum": float(group["momentum"]),
                "weight_decay": float(group["weight_decay"]),
            }
            for group in optimizer.param_groups
        ],
    }


def build_scaled_sgd(parameter_groups, config: dict[str, object]) -> ScaledSGD:
    options = config["groups"]
    assert isinstance(options, list)
    groups = [
        {"params": parameters, **group_options}
        for parameters, group_options in zip(parameter_groups, options, strict=True)
    ]
    first = options[0]
    return ScaledSGD(
        groups,
        scale=float(config["scale"]),
        lr=float(first["lr"]),
        momentum=float(first["momentum"]),
        weight_decay=float(first["weight_decay"]),
    )


def build_drifted_scaled_sgd(parameter_groups, config: dict[str, object]) -> ScaledSGD:
    drifted = {**config, "scale": float(config["scale"]) + 0.25}
    return build_scaled_sgd(parameter_groups, drifted)


def build_reversed_scaled_sgd(parameter_groups, config: dict[str, object]) -> ScaledSGD:
    return build_scaled_sgd(list(reversed(parameter_groups)), config)


def scaled_sgd_codecs() -> TorchOptimizerCodecRegistry:
    return TorchOptimizerCodecRegistry().register(
        "tests.scaled-sgd.v1",
        ScaledSGD,
        encode_config=encode_scaled_sgd,
        build=build_scaled_sgd,
    )


def scaled_sgd_experiment(tmp_path) -> TorchExperiment:
    torch.manual_seed(11)
    inputs = torch.linspace(-1, 1, 8).unsqueeze(1)
    targets = (inputs * 0.4) + 0.2
    model = nn.Linear(1, 1)
    optimizer = ScaledSGD(
        [
            {"params": [model.weight], "lr": 0.03, "momentum": 0.8, "weight_decay": 0.01},
            {"params": [model.bias], "lr": 0.01, "momentum": 0.8, "weight_decay": 0.0},
        ],
        lr=0.03,
        momentum=0.8,
        scale=0.5,
    )
    nn.MSELoss()(model(inputs), targets).backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return (
        TorchExperiment("custom-optimizer-codec")
        .artifacts(tmp_path)
        .torch(
            model=model,
            optimizer=optimizer,
            dataloader=DataLoader(TensorDataset(inputs, targets), batch_size=2),
            loss_fn=nn.MSELoss(),
            device="cpu",
        )
        .goal(primary_metric="loss", max_steps=2)
    )


def test_custom_optimizer_codec_roundtrips_state_and_named_parameter_groups(tmp_path) -> None:
    exp = scaled_sgd_experiment(tmp_path)
    codecs = scaled_sgd_codecs()
    spec = exp.export_execution_spec(optimizer_codecs=codecs)
    restored = TorchExecutionSpec.from_dict(json.loads(json.dumps(spec.to_dict())))

    assert restored.optimizer.codec_id == "tests.scaled-sgd.v1"
    assert restored.optimizer.optimizer_type == f"{ScaledSGD.__module__}.{ScaledSGD.__qualname__}"
    assert restored.optimizer.codec_config == encode_scaled_sgd(exp.torch_adapter.components.optimizer)
    assert restored.optimizer.parameter_groups == [["weight"], ["bias"]]

    components = build_components_from_spec(restored, optimizer_codecs=scaled_sgd_codecs())
    assert type(components.optimizer) is ScaledSGD
    assert components.optimizer.scale == 0.5
    assert [group["lr"] for group in components.optimizer.param_groups] == [0.03, 0.01]
    assert len(components.optimizer.state) == 2
    assert components.optimizer.state_dict()["param_groups"][1]["params"] == [1]

    result = run_spec(restored, optimizer_codecs=scaled_sgd_codecs())
    assert result.state.status in {"goal_reached", "max_steps_reached"}


def test_custom_optimizer_codec_fails_closed_on_missing_identity_config_or_group_drift(tmp_path) -> None:
    spec = scaled_sgd_experiment(tmp_path).export_execution_spec(optimizer_codecs=scaled_sgd_codecs())
    model = nn.Linear(1, 1)

    with pytest.raises(ValueError, match="pass optimizer_codecs explicitly"):
        build_optimizer_from_spec(spec, model)

    wrong_type = TorchOptimizerCodecRegistry().register(
        "tests.scaled-sgd.v1",
        AlternateScaledSGD,
        encode_config=encode_scaled_sgd,
        build=lambda groups, config: AlternateScaledSGD(groups, scale=float(config["scale"])),
    )
    with pytest.raises(ValueError, match="registered for"):
        build_optimizer_from_spec(spec, model, optimizer_codecs=wrong_type)

    drifted_config = TorchOptimizerCodecRegistry().register(
        "tests.scaled-sgd.v1",
        ScaledSGD,
        encode_config=encode_scaled_sgd,
        build=build_drifted_scaled_sgd,
    )
    with pytest.raises(ValueError, match="did not preserve its encoded configuration"):
        build_optimizer_from_spec(spec, model, optimizer_codecs=drifted_config)

    drifted_groups = TorchOptimizerCodecRegistry().register(
        "tests.scaled-sgd.v1",
        ScaledSGD,
        encode_config=encode_scaled_sgd,
        build=build_reversed_scaled_sgd,
    )
    with pytest.raises(ValueError, match="did not preserve its parameter groups"):
        build_optimizer_from_spec(spec, model, optimizer_codecs=drifted_groups)


def test_optimizer_codec_registration_and_spec_validation_reject_unsafe_shapes() -> None:
    with pytest.raises(TypeError, match="Optimizer subclass"):
        TorchOptimizerCodecRegistry().register(
            "tests.invalid.v1",
            nn.Linear,
            encode_config=lambda _optimizer: {},
            build=lambda _groups, _config: nn.Linear(1, 1),
        )

    spec = scaled_sgd_experiment("artifacts").export_execution_spec(optimizer_codecs=scaled_sgd_codecs())
    spec.optimizer.parameter_groups[1].append("weight")
    with pytest.raises(ValueError, match="multiple groups"):
        TorchExecutionSpec.from_dict(spec.to_dict())

    spec = scaled_sgd_experiment("artifacts").export_execution_spec(optimizer_codecs=scaled_sgd_codecs())
    spec.optimizer.state_dict = {}
    with pytest.raises(ValueError, match="must preserve optimizer state"):
        TorchExecutionSpec.from_dict(spec.to_dict())


def test_optimizer_codec_worker_subset_requires_spawn_picklable_builder() -> None:
    codecs = TorchOptimizerCodecRegistry().register(
        "tests.local-optimizer.v1",
        ScaledSGD,
        encode_config=encode_scaled_sgd,
        build=lambda groups, config: ScaledSGD(groups, scale=float(config["scale"])),
    )

    with pytest.raises(ValueError, match="spawn-picklable"):
        codecs.worker_subset({"tests.local-optimizer.v1"})
