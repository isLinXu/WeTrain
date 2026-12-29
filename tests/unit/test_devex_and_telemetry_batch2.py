"""Unit tests for DevEx & Telemetry Batch 2:
- wetrain.integrations.auto_attach (duck-typed + explicit 14-framework dispatch)
- TelemetryRouter, JSONLTelemetrySink, SwanLab/W&B sinks, AlertWebhookSink (Lark/Slack cooldown & fault isolation)
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from wetrain.core.experiment import Experiment
from wetrain.governance import (
    AlertWebhookSink,
    ControlPlaneEvent,
    JSONLTelemetrySink,
    SwanLabTelemetrySink,
    TelemetryRouter,
)
from wetrain.integrations import (
    DeepSpeedControlAdapter,
    MLXLMControlAdapter,
    TorchTitanControlAdapter,
    TRLControlCallback,
    auto_attach,
    detect_framework,
)


class _DummyTorchOpt:
    def __init__(self, lr: float = 1e-4) -> None:
        self.param_groups = [{"lr": lr}]


class _DummyDeepSpeedEngine:
    def __init__(self) -> None:
        self.optimizer = _DummyTorchOpt(1e-4)

    def allreduce_gradients(self) -> None:
        pass


class _DummyMLXOpt:
    def __init__(self, lr: float = 1e-4) -> None:
        self.learning_rate = lr


class _DummyHFTrainer:
    def __init__(self) -> None:
        self.optimizer = _DummyTorchOpt(1e-4)
        self.callbacks: list[Any] = []

    def add_callback(self, cb: Any) -> None:
        self.callbacks.append(cb)


def test_auto_attach_duck_typed_detection_and_dispatch(tmp_path: Path) -> None:
    exp = Experiment("auto-attach-test", artifact_dir=tmp_path, enable_checkpoints=False).model("sim")
    bridge = exp.bridge()

    ds_engine = _DummyDeepSpeedEngine()
    assert detect_framework(ds_engine) == "deepspeed"
    assert isinstance(auto_attach(bridge, target=ds_engine), DeepSpeedControlAdapter)

    titan_container = SimpleNamespace(optimizers=[_DummyTorchOpt(1e-4)])
    assert detect_framework(titan_container) == "torchtitan"
    assert isinstance(auto_attach(bridge, target=titan_container), TorchTitanControlAdapter)

    mlx_opt = _DummyMLXOpt(1e-4)
    assert detect_framework(mlx_opt) == "mlx_lm"
    assert isinstance(auto_attach(bridge, target=mlx_opt), MLXLMControlAdapter)

    hf_trainer = _DummyHFTrainer()
    assert detect_framework(hf_trainer) == "trl"
    cb = auto_attach(bridge, target=hf_trainer)
    assert isinstance(cb, TRLControlCallback)
    assert cb in hf_trainer.callbacks

    bridge.finish()


def test_telemetry_router_jsonl_swanlab_lark_webhook_and_isolation(tmp_path: Path) -> None:
    jsonl_path = tmp_path / "events.jsonl"
    captured_webhooks: list[dict[str, Any]] = []
    captured_swanlab: list[tuple[dict[str, Any], int]] = []
    now = [100.0]

    def _fake_transport(url: str, body: Any, timeout: float) -> int:
        captured_webhooks.append({"url": url, "body": dict(body), "timeout": timeout})
        return 200

    class _FakeSwanLab:
        @staticmethod
        def log(data: dict[str, Any], step: int = 0) -> None:
            captured_swanlab.append((dict(data), step))

    class _BrokenSink:
        def emit(self, event: ControlPlaneEvent) -> None:
            raise RuntimeError("network down")

    webhook = AlertWebhookSink(
        "https://open.feishu.cn/open-apis/bot/v2/hook/test-placeholder",
        provider="lark",
        min_severity="warning",
        cooldown_seconds=30.0,
        transport=_fake_transport,
        clock=lambda: now[0],
    )
    router = TelemetryRouter(
        [
            JSONLTelemetrySink(jsonl_path),
            SwanLabTelemetrySink(swanlab_module=_FakeSwanLab),
            webhook,
            _BrokenSink(),
        ]
    )

    # Info event -> logged to JSONL & SwanLab, suppressed by webhook
    router.emit(ControlPlaneEvent(event_type="step_ok", step=1, severity="info", metrics={"loss": 1.2}))
    assert webhook.sent_count == 0 and webhook.suppressed_count == 1
    assert len(router.errors) == 1  # BrokenSink isolated

    # Critical pre-commit reject -> triggers Lark webhook
    router.emit(
        ControlPlaneEvent(
            event_type="pre_commit_reject",
            step=2,
            severity="critical",
            message="KL spike intercepted before optim_step",
            metrics={"kl": 12.5},
        )
    )
    assert webhook.sent_count == 1
    assert captured_webhooks[0]["body"]["msg_type"] == "text"
    assert "pre_commit_reject" in captured_webhooks[0]["body"]["content"]["text"]

    # Immediate duplicate within cooldown -> throttled
    now[0] = 110.0
    router.emit(ControlPlaneEvent(event_type="pre_commit_reject", step=3, severity="critical"))
    assert webhook.sent_count == 1 and webhook.suppressed_count == 2

    # After cooldown -> sent again
    now[0] = 140.0
    router.emit(ControlPlaneEvent(event_type="pre_commit_reject", step=4, severity="critical"))
    assert webhook.sent_count == 2

    lines = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 4
    assert len(captured_swanlab) == 4
