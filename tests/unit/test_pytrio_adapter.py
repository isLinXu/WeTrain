"""Unit tests for the thin PyTRIO control-plane integration."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from wetrain import (
    EarlyStoppingAgent,
    Experiment,
    InterventionPolicy,
    PlateauLRDecayAgent,
    StageMachineAgent,
)
from wetrain.integrations import (
    PyTRIOAdamParams,
    PyTRIOControlAdapter,
    build_pytrio_adapter,
    extract_pytrio_metrics,
    pytrio_learning_rate_binding,
)


@dataclass(frozen=True)
class _FakeNativeAdamParams:
    learning_rate: float
    beta1: float = 0.9
    beta2: float = 0.95
    eps: float = 1e-12
    weight_decay: float = 0.0
    grad_clip_norm: float = 0.0


@dataclass
class _FakeFuture:
    payload: Any

    def result(self) -> Any:
        return self.payload


@dataclass
class _FakeFwdBwdResult:
    loss: float
    metrics: dict[str, Any]


@dataclass
class _FakeSaveResult:
    path: str


class _FakeTrainingClient:
    def __init__(self) -> None:
        self.consumed_params: list[Any] = []
        self.saved: list[tuple[str, str]] = []
        self.loaded: list[str] = []

    def optim_step(self, adam_params: Any) -> _FakeFuture:
        self.consumed_params.append(adam_params)
        return _FakeFuture({"metrics": {"optim_ok": 1.0}})

    def save_state(self, name: str) -> _FakeFuture:
        path = f"pytrio://cluster/run/{name}"
        self.saved.append((name, path))
        return _FakeFuture(_FakeSaveResult(path=path))

    def load_state(self, path: str) -> _FakeFuture:
        self.loaded.append(path)
        return _FakeFuture({"path": path})


def test_adam_params_validation_and_native_conversion() -> None:
    with pytest.raises(ValueError, match="learning_rate"):
        PyTRIOAdamParams(learning_rate=0.0)
    with pytest.raises(ValueError, match="learning_rate"):
        PyTRIOAdamParams(learning_rate=float("nan"))

    params = PyTRIOAdamParams(learning_rate=2e-4, weight_decay=0.01, grad_clip_norm=1.0)
    native = params.to_pytrio(adam_params_cls=_FakeNativeAdamParams)
    assert isinstance(native, _FakeNativeAdamParams)
    assert native.learning_rate == pytest.approx(2e-4)
    assert native.weight_decay == pytest.approx(0.01)
    assert native.grad_clip_norm == pytest.approx(1.0)


def test_extract_pytrio_metrics_resolves_futures_and_filters_non_finite() -> None:
    fwdbwd = _FakeFuture(
        _FakeFwdBwdResult(
            loss=1.75,
            metrics={"loss": 1.75, "grad_norm": 0.9, "bad_nan": float("nan"), "flag": True},
        )
    )
    optim = _FakeFuture({"metrics": {"step_ms": 42.5, "inf_val": float("inf")}})
    extracted = extract_pytrio_metrics(fwdbwd, optim, extra_metrics={"val_loss": 1.6})
    assert extracted == {"loss": 1.75, "grad_norm": 0.9, "step_ms": 42.5, "val_loss": 1.6}


def test_pytrio_learning_rate_binding_updates_container() -> None:
    box = [PyTRIOAdamParams(learning_rate=1e-3)]
    binding = pytrio_learning_rate_binding(lambda: box[0], lambda p: box.__setitem__(0, p))
    assert binding.current() == pytest.approx(1e-3)
    assert binding.target == "pytrio.adam_params.learning_rate"
    binding.write(5e-4)
    assert box[0].learning_rate == pytest.approx(5e-4)
    assert binding.current() == pytest.approx(5e-4)


def test_pytrio_adapter_governed_lr_sync_and_native_params(tmp_path: Path) -> None:
    exp = (
        Experiment("pytrio-plateau", artifact_dir=tmp_path, enable_checkpoints=False)
        .model("qwen-lora")
        .optimizer("adamw", learning_rate=1e-4)
        .goal(primary_metric="loss", direction="min", target=0.1, max_steps=10)
        .interventions(InterventionPolicy.learning_rate(max_calls=5, cooldown_steps=0, min_lr=1e-5, max_lr=1e-3))
        .agent(PlateauLRDecayAgent(metric="loss", patience=2, factor=0.5, min_lr=1e-5, cooldown_steps=0))
    )
    bridge = exp.bridge()
    adapter = build_pytrio_adapter(
        bridge,
        learning_rate=1e-4,
        grad_clip_norm=1.0,
        adam_params_cls=_FakeNativeAdamParams,
    )
    client = _FakeTrainingClient()

    losses = [2.0, 2.0, 2.0, 2.0]
    for step, loss in enumerate(losses, start=1):
        params = adapter.current_adam_params()
        assert isinstance(params, _FakeNativeAdamParams)
        optim_fut = client.optim_step(params)
        fwdbwd_fut = _FakeFuture({"metrics": {"loss": loss}})
        adapter.report_pytrio_step(fwdbwd_fut, optim_fut, step=step)

    consumed_lrs = [p.learning_rate for p in client.consumed_params]
    # Steps 1..3 run at 1e-4; step 3 triggers decay to 5e-5; step 4 consumes 5e-5.
    assert consumed_lrs == [pytest.approx(1e-4), pytest.approx(1e-4), pytest.approx(1e-4), pytest.approx(5e-5)]
    assert adapter.adam_params.grad_clip_norm == pytest.approx(1.0)
    adapter.finish()


def test_pytrio_adapter_save_and_restore_state_replays_governed_lr(tmp_path: Path) -> None:
    def _make_adapter() -> PyTRIOControlAdapter:
        exp = (
            Experiment("pytrio-ckpt", artifact_dir=tmp_path, enable_checkpoints=True)
            .model("qwen-lora")
            .optimizer("adamw", learning_rate=1e-4)
            .goal(primary_metric="loss", direction="min", target=0.1, max_steps=10)
            .interventions(InterventionPolicy.stage_machine(max_calls=20, min_lr=1e-5, max_lr=1e-3))
            .agent(
                StageMachineAgent(
                    metric="loss",
                    warmup_steps=2,
                    target_lr=1e-4,
                    min_lr=1e-5,
                    plateau_patience=2,
                    enable_mild_reduce=False,
                    aggressive_factor=0.5,
                    cooldown_steps=0,
                )
            )
        )
        return build_pytrio_adapter(exp.bridge(), learning_rate=1e-4, adam_params_cls=_FakeNativeAdamParams)

    client = _FakeTrainingClient()
    adapter = _make_adapter()
    # Steps 1..2 warmup to 1e-4; step 3 sets best=1.5; steps 4..5 stall -> decay to 5e-5 at step 5.
    for step, loss in [(1, 2.0), (2, 1.8), (3, 1.5), (4, 1.5), (5, 1.5)]:
        adapter.report_pytrio_step(_FakeFuture({"metrics": {"loss": loss}}), step=step)
    assert adapter.current_adam_params().learning_rate == pytest.approx(5e-5)

    save_res, sidecar = adapter.save_state_and_publish(client, step=5, required=True)
    assert save_res.path == "pytrio://cluster/run/wetrain-step-5"
    assert sidecar is not None
    adapter.finish()

    # Fresh adapter restores sidecar + replays governed LR (5e-5) + loads remote PyTRIO state.
    resumed = _make_adapter()
    assert resumed.current_adam_params().learning_rate == pytest.approx(1e-4)
    resumed.restore_state(client, step=5)
    assert resumed.current_adam_params().learning_rate == pytest.approx(5e-5)
    assert client.loaded == ["pytrio://cluster/run/wetrain-step-5"]
    resumed.finish()


def test_pytrio_adapter_respects_early_stop(tmp_path: Path) -> None:
    exp = (
        Experiment("pytrio-stop", artifact_dir=tmp_path, enable_checkpoints=False)
        .model("qwen-lora")
        .optimizer("adamw", learning_rate=1e-4)
        .goal(primary_metric="val_loss", direction="min", target=0.0, max_steps=10)
        .agent(EarlyStoppingAgent(metric="val_loss", patience=2))
    )
    adapter = build_pytrio_adapter(exp.bridge(), learning_rate=1e-4)
    stopped_at = None
    for step, val_loss in [(1, 1.5), (2, 1.5), (3, 1.5), (4, 1.5)]:
        res = adapter.report_pytrio_step(
            _FakeFuture({"metrics": {"loss": 1.4}}),
            extra_metrics={"val_loss": val_loss},
            step=step,
        )
        if res.should_stop:
            stopped_at = step
            break
    assert stopped_at == 3
    adapter.finish()


def test_pytrio_adapter_async_save_restore_and_swanlab_url(tmp_path: Path) -> None:
    import asyncio

    class _AsyncFuture:
        def __init__(self, payload: Any) -> None:
            self._payload = payload

        def __await__(self) -> Any:
            async def _inner() -> Any:
                return self._payload

            return _inner().__await__()

    class _AsyncClient:
        def __init__(self) -> None:
            self.loaded_with_opt: list[str] = []

        async def save_state_async(self, name: str) -> _AsyncFuture:
            return _AsyncFuture(_FakeSaveResult(path=f"trio://cluster/async/{name}"))

        async def load_state_with_optimizer_async(self, path: str) -> _AsyncFuture:
            self.loaded_with_opt.append(path)
            return _AsyncFuture({"restored": path})

    class _FakeSwanLabRun:
        url = "https://swanlab.cn/@demo/project/runs/abc123"

    def _make_adapter() -> PyTRIOControlAdapter:
        exp = (
            Experiment("pytrio-async-ckpt", artifact_dir=tmp_path, enable_checkpoints=True)
            .model("qwen-lora")
            .optimizer("adamw", learning_rate=1e-4)
            .goal(primary_metric="loss", direction="min", target=0.1, max_steps=10)
            .interventions(InterventionPolicy.learning_rate(max_calls=5, cooldown_steps=0, min_lr=1e-5, max_lr=1e-3))
            .agent(PlateauLRDecayAgent(metric="loss", patience=2, factor=0.5, min_lr=1e-5, cooldown_steps=0))
        )
        return build_pytrio_adapter(exp.bridge(), learning_rate=1e-4, adam_params_cls=_FakeNativeAdamParams)

    async def _run() -> None:
        client = _AsyncClient()
        adapter = _make_adapter()
        recorded_url = adapter.attach_swanlab_run(_FakeSwanLabRun())
        assert recorded_url == "https://swanlab.cn/@demo/project/runs/abc123"
        assert adapter.bridge.state.diagnostics["swanlab_url"] == recorded_url

        for step in (1, 2, 3):
            adapter.report_pytrio_step(_FakeFuture({"metrics": {"loss": 2.0}}), step=step)
        assert adapter.current_adam_params().learning_rate == pytest.approx(5e-5)

        save_res, sidecar = await adapter.save_state_and_publish_async(client, step=3, required=True)
        assert save_res.path == "trio://cluster/async/wetrain-step-3"
        assert sidecar is not None
        adapter.finish()

        resumed = _make_adapter()
        await resumed.restore_state_async(client, step=3, restore_optimizer=True)
        assert resumed.current_adam_params().learning_rate == pytest.approx(5e-5)
        assert client.loaded_with_opt == ["trio://cluster/async/wetrain-step-3"]
        resumed.finish()

    asyncio.run(_run())
