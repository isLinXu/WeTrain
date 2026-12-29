from __future__ import annotations

import json

import pytest

torch = pytest.importorskip("torch")
from torch import nn  # noqa: E402
from torch.optim.lr_scheduler import StepLR  # noqa: E402
from torch.utils.data import DataLoader, TensorDataset  # noqa: E402

from wetrain import (  # noqa: E402
    TorchExecutionSpec,
    TorchExperiment,
    TorchSchedulerCodecRegistry,
    build_components_from_spec,
)
from wetrain.ops.spec_runner import build_scheduler_from_spec, run_spec  # noqa: E402


class MultiplicativeStepLR(StepLR):
    def __init__(self, optimizer, *, step_size: int, gamma: float, decay_scale: float) -> None:
        self.decay_scale = float(decay_scale)
        super().__init__(optimizer, step_size=step_size, gamma=gamma * self.decay_scale)


class AlternateMultiplicativeStepLR(MultiplicativeStepLR):
    pass


def encode_multiplicative_scheduler(scheduler: MultiplicativeStepLR) -> dict[str, int | float]:
    return {
        "step_size": scheduler.step_size,
        "gamma": scheduler.gamma / scheduler.decay_scale,
        "decay_scale": scheduler.decay_scale,
    }


def build_multiplicative_scheduler(optimizer, config: dict[str, int | float]) -> MultiplicativeStepLR:
    return MultiplicativeStepLR(optimizer, **config)


def build_drifted_scheduler(optimizer, config: dict[str, int | float]) -> MultiplicativeStepLR:
    drifted = {**config, "decay_scale": float(config["decay_scale"]) + 0.1}
    return MultiplicativeStepLR(optimizer, **drifted)


def build_unbound_scheduler(optimizer, config: dict[str, int | float]) -> MultiplicativeStepLR:
    detached_optimizer = torch.optim.SGD(
        optimizer.param_groups[0]["params"],
        lr=float(optimizer.param_groups[0]["lr"]),
    )
    return MultiplicativeStepLR(detached_optimizer, **config)


def multiplicative_scheduler_codecs() -> TorchSchedulerCodecRegistry:
    return TorchSchedulerCodecRegistry().register(
        "tests.multiplicative-step-lr.v1",
        MultiplicativeStepLR,
        encode_config=encode_multiplicative_scheduler,
        build=build_multiplicative_scheduler,
    )


def scheduler_experiment(tmp_path) -> TorchExperiment:
    torch.manual_seed(17)
    inputs = torch.linspace(-1, 1, 8).unsqueeze(1)
    targets = (inputs * 0.3) + 0.15
    model = nn.Linear(1, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.08, momentum=0.9)
    scheduler = MultiplicativeStepLR(
        optimizer,
        step_size=1,
        gamma=0.5,
        decay_scale=0.5,
    )
    nn.MSELoss()(model(inputs), targets).backward()
    optimizer.step()
    scheduler.step()
    optimizer.zero_grad(set_to_none=True)
    return (
        TorchExperiment("custom-scheduler-codec")
        .artifacts(tmp_path)
        .torch(
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            dataloader=DataLoader(TensorDataset(inputs, targets), batch_size=2),
            loss_fn=nn.MSELoss(),
            device="cpu",
        )
        .goal(primary_metric="loss", max_steps=2)
    )


def test_custom_scheduler_codec_roundtrips_config_state_and_optimizer_binding(tmp_path) -> None:
    exp = scheduler_experiment(tmp_path)
    codecs = multiplicative_scheduler_codecs()
    spec = exp.export_execution_spec(scheduler_codecs=codecs)
    restored = TorchExecutionSpec.from_dict(json.loads(json.dumps(spec.to_dict())))

    assert restored.scheduler is not None
    assert restored.scheduler.codec_id == "tests.multiplicative-step-lr.v1"
    assert restored.scheduler.scheduler_type == (
        f"{MultiplicativeStepLR.__module__}.{MultiplicativeStepLR.__qualname__}"
    )
    assert restored.scheduler.codec_config == {"step_size": 1, "gamma": 0.5, "decay_scale": 0.5}

    components = build_components_from_spec(restored, scheduler_codecs=multiplicative_scheduler_codecs())
    assert type(components.scheduler) is MultiplicativeStepLR
    assert components.scheduler is not None
    assert components.scheduler.optimizer is components.optimizer
    assert components.scheduler.decay_scale == 0.5
    assert components.scheduler.last_epoch == exp.torch_adapter.components.scheduler.last_epoch
    assert components.optimizer.param_groups[0]["lr"] == pytest.approx(
        exp.torch_adapter.components.optimizer.param_groups[0]["lr"]
    )

    direct_scheduler = build_scheduler_from_spec(
        restored,
        components.optimizer,
        scheduler_codecs=multiplicative_scheduler_codecs(),
    )
    assert direct_scheduler is not None
    assert direct_scheduler.optimizer is components.optimizer

    result = run_spec(restored, scheduler_codecs=multiplicative_scheduler_codecs())
    assert result.state.status in {"goal_reached", "max_steps_reached"}


def test_custom_scheduler_codec_rejects_missing_identity_config_and_optimizer_binding(tmp_path) -> None:
    spec = scheduler_experiment(tmp_path).export_execution_spec(scheduler_codecs=multiplicative_scheduler_codecs())
    model = nn.Linear(1, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.08)

    with pytest.raises(ValueError, match="pass scheduler_codecs explicitly"):
        build_scheduler_from_spec(spec, optimizer)

    wrong_type = TorchSchedulerCodecRegistry().register(
        "tests.multiplicative-step-lr.v1",
        AlternateMultiplicativeStepLR,
        encode_config=encode_multiplicative_scheduler,
        build=lambda opt, config: AlternateMultiplicativeStepLR(opt, **config),
    )
    with pytest.raises(ValueError, match="registered for"):
        build_scheduler_from_spec(spec, optimizer, scheduler_codecs=wrong_type)

    drifted_config = TorchSchedulerCodecRegistry().register(
        "tests.multiplicative-step-lr.v1",
        MultiplicativeStepLR,
        encode_config=encode_multiplicative_scheduler,
        build=build_drifted_scheduler,
    )
    with pytest.raises(ValueError, match="did not preserve its encoded configuration"):
        build_scheduler_from_spec(spec, optimizer, scheduler_codecs=drifted_config)

    unbound = TorchSchedulerCodecRegistry().register(
        "tests.multiplicative-step-lr.v1",
        MultiplicativeStepLR,
        encode_config=encode_multiplicative_scheduler,
        build=build_unbound_scheduler,
    )
    with pytest.raises(ValueError, match="bind to the supplied optimizer"):
        build_scheduler_from_spec(spec, optimizer, scheduler_codecs=unbound)

    drifted_state = TorchExecutionSpec.from_dict(spec.to_dict())
    assert drifted_state.scheduler is not None
    encoded_scheduler_state = drifted_state.scheduler.state_dict
    assert encoded_scheduler_state.get("__type__") == "dict"
    for state_item in encoded_scheduler_state["items"]:
        if state_item[0] == "gamma":
            state_item[1] = 0.9
            break
    with pytest.raises(ValueError, match="state did not preserve its encoded configuration"):
        build_scheduler_from_spec(
            drifted_state,
            optimizer,
            scheduler_codecs=multiplicative_scheduler_codecs(),
        )


def test_custom_scheduler_specs_reject_missing_state_and_unregistered_scheduler(tmp_path) -> None:
    spec = scheduler_experiment(tmp_path).export_execution_spec(scheduler_codecs=multiplicative_scheduler_codecs())
    assert spec.scheduler is not None
    spec.scheduler.state_dict = {}
    with pytest.raises(ValueError, match="must preserve scheduler state"):
        TorchExecutionSpec.from_dict(spec.to_dict())

    exp = scheduler_experiment(tmp_path)
    with pytest.raises(ValueError, match="require a registered TorchSchedulerCodec"):
        exp.export_execution_spec()


def test_scheduler_codec_registry_rejects_non_scheduler_types_and_local_worker_builders() -> None:
    with pytest.raises(TypeError, match="LRScheduler subclass"):
        TorchSchedulerCodecRegistry().register(
            "tests.invalid-scheduler.v1",
            nn.Linear,
            encode_config=lambda _scheduler: {},
            build=lambda _optimizer, _config: nn.Linear(1, 1),
        )

    codecs = TorchSchedulerCodecRegistry().register(
        "tests.local-scheduler.v1",
        MultiplicativeStepLR,
        encode_config=encode_multiplicative_scheduler,
        build=lambda optimizer, config: MultiplicativeStepLR(optimizer, **config),
    )
    with pytest.raises(ValueError, match="spawn-picklable"):
        codecs.worker_subset({"tests.local-scheduler.v1"})
