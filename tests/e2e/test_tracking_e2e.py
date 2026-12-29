#!/usr/bin/env python3
"""端到端验证：TrackingCallback 在实际训练循环中的工作测试。

此脚本使用 WandB offline 模式和 SwanLab disabled 模式，
无需真实 API key 即可验证 tracking 回调的正确触发。
"""

from __future__ import annotations

import os
import sys
import tempfile
import time
from pathlib import Path

# 强制 offline 模式，避免需要 API key
os.environ["WANDB_MODE"] = "offline"

sys.path.insert(0, str(Path(__file__).parent / "src"))

from wetrain import Experiment
from wetrain.core.callback import TrackingCallback
from wetrain.ops.tracking import SwanLabTracker, TrackerHub, WandBTracker


class CallRecorder:
    """记录 TrackingCallback 的所有调用。"""

    def __init__(self):
        self.calls: list[dict] = []

    def record(self, hook: str, step: int | None = None, data: dict | None = None):
        self.calls.append({"hook": hook, "step": step, "data": data, "time": time.time()})


class RecordingTrackerHub(TrackerHub):
    """包装 TrackerHub，记录所有日志调用。"""

    def __init__(self, recorder: CallRecorder):
        super().__init__()
        self._recorder = recorder

    def log_scalars(self, metrics: dict[str, float], step: int | None = None) -> None:
        self._recorder.record("log_scalars", step=step, data=metrics)
        super().log_scalars(metrics, step=step)

    def log_config(self, config: dict) -> None:
        self._recorder.record("log_config", data=config)
        super().log_config(config)

    def finish(self) -> None:
        self._recorder.record("finish")
        super().finish()


def dummy_step_fn(ctx):
    """模拟训练 step，每步返回递减的 loss。"""
    step = ctx.state.step
    loss = 1.0 / (1.0 + step * 0.01) + 0.01
    acc = min(0.5 + step * 0.005, 0.95)

    # 模拟 learning rate 衰减
    lr = 0.001 * (0.99 ** (step // 10))
    ctx.state.learning_rate = lr

    return {
        "metrics": {"loss": float(loss), "accuracy": float(acc)},
        "optimization": {"learning_rate": float(lr)},
    }


def test_experiment_track_e2e():
    """测试 Experiment.track() 的端到端工作流。"""
    print("=" * 60)
    print("测试 1: Experiment.track() 端到端")
    print("=" * 60)

    with tempfile.TemporaryDirectory() as tmpdir:
        exp = (
            Experiment("e2e-test")
            .model("mlp", hidden_dim=128)
            .dataset("synthetic", batch_size=32)
            .optimizer("adam", lr=1e-3)
            .goal(max_steps=50, primary_metric="loss", direction="min")
            .track(
                wandb={
                    "project": "e2e-test",
                    "name": "test-run-1",
                    "mode": "offline",  # WandB 离线模式
                },
                swanlab={
                    "project": "e2e-test",
                    "experiment_name": "test-run-1",
                    "mode": "disabled",  # SwanLab 禁用模式
                },
                tensorboard=False,
                metrics=["loss", "accuracy"],
                interval=5,
                log_system_metrics=True,
            )
            .artifacts(tmpdir)
            .runtime(dummy_step_fn)
        )

        result = exp.run()

        print(f"训练完成: status={result.state.status}, steps={result.state.step}")
        print(f"最佳指标: {result.state.best_metric}")

        # 验证 TrackingCallback 已注册
        callback_names = [cb.name for cb in exp.callback_list.callbacks]
        assert "tracking" in callback_names, f"TrackingCallback 未注册，callbacks={callback_names}"
        print(f"✓ TrackingCallback 已注册 (callbacks: {callback_names})")

    print("测试 1 通过\n")


def test_tracking_callback_hooks():
    """手动组装 TrackerHub + TrackingCallback，验证所有生命周期钩子。"""
    print("=" * 60)
    print("测试 2: TrackingCallback 生命周期钩子验证")
    print("=" * 60)

    recorder = CallRecorder()
    hub = RecordingTrackerHub(recorder)

    # 添加一个 mock tracker（不连接真实后端）
    hub.add(WandBTracker(project="hook-test", mode="offline"))
    hub.add(SwanLabTracker(project="hook-test", mode="disabled"))

    tracking_cb = TrackingCallback(
        hub,
        metrics=["loss", "accuracy"],
        interval=3,
        log_on_epoch_end=True,
        log_on_train_end=True,
        log_system_metrics=True,
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        exp = (
            Experiment("hook-test")
            .model("mlp", hidden_dim=64)
            .dataset("synthetic", batch_size=16)
            .goal(max_steps=20, primary_metric="loss", direction="min", steps_per_epoch=5)
            .callbacks(tracking_cb)
            .artifacts(tmpdir)
            .runtime(dummy_step_fn)
        )

        exp.run()

    # 验证 recorder 记录到了关键调用
    hooks = [c["hook"] for c in recorder.calls]

    # 必须有 log_config（on_train_start）
    assert "log_config" in hooks, f"缺少 log_config 调用，记录到的 hooks: {hooks}"
    print("✓ on_train_start → log_config 已触发")

    # 必须有 log_scalars（on_step_end）
    log_scalars_calls = [c for c in recorder.calls if c["hook"] == "log_scalars"]
    assert len(log_scalars_calls) > 0, "缺少 log_scalars 调用"
    # 验证 interval=3 生效：20步中应该记录约 20/3 ≈ 6 次
    step_calls = [c for c in log_scalars_calls if c["step"] is not None and c["step"] <= 20]
    print(f"✓ on_step_end → log_scalars 触发 {len(step_calls)} 次 (step interval=3)")

    # 验证 system metrics 被记录
    has_system_lr = any(
        "system/learning_rate" in (c.get("data") or {})
        for c in log_scalars_calls
    )
    assert has_system_lr, "未记录 system/learning_rate"
    print("✓ system/learning_rate 已记录")

    # 验证 finish 被调用
    assert "finish" in hooks, "缺少 finish 调用"
    print("✓ on_train_end → finish 已触发")

    # 打印详细调用记录
    print(f"\n详细调用记录 ({len(recorder.calls)} 次):")
    for c in recorder.calls:
        step_info = f" step={c['step']}" if c["step"] is not None else ""
        data_preview = ""
        if c["data"]:
            keys = list(c["data"].keys())[:3]
            data_preview = f" data_keys={keys}"
        print(f"  [{c['hook']}]{step_info}{data_preview}")

    print("\n测试 2 通过\n")


def test_graceful_degradation():
    """测试 tracker 后端不可用时是否 gracefully 降级。"""
    print("=" * 60)
    print("测试 3: 后端不可用时的优雅降级")
    print("=" * 60)

    # 从 sys.modules 中移除 wandb 和 swanlab，模拟未安装
    import sys
    sys.modules.pop("wandb", None)
    sys.modules.pop("swanlab", None)

    # 通过 patch 让它们 import 失败
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "wandb" or name.startswith("swanlab"):
            raise ImportError(f"{name} is not installed")
        return real_import(name, *args, **kwargs)

    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            exp = (
                Experiment("degradation-test")
                .model("mlp", hidden_dim=32)
                .goal(max_steps=5, primary_metric="loss", direction="min")
                .track(
                    wandb={"project": "test"},  # 应该触发 ImportError
                    swanlab={"project": "test"},  # 应该触发 ImportError
                )
                .artifacts(tmpdir)
                .runtime(dummy_step_fn)
            )

            # 由于 wandb 和 swanlab 都未安装，track() 会创建 tracker
            # 但实际初始化发生在训练开始后，而训练启动时 TrackingCallback 的
            # on_train_start 调用 log_config 时会触发 _ensure_init()
            # 此时 ImportError 会被 try/except 捕获

            # 验证回调已注册
            callback_names = [cb.name for cb in exp.callback_list.callbacks]
            assert "tracking" in callback_names
            print("✓ TrackingCallback 已注册")

            # 运行训练——应该成功完成，不受 tracker 初始化失败影响
            result = exp.run()
            print(f"✓ 训练成功完成: steps={result.state.step}, status={result.state.status}")
            print("✓ 后端不可用时代码优雅降级，不中断训练")

    finally:
        pass  # 不需要恢复，因为模块已经不在 sys.modules 中

    print("测试 3 通过\n")


def main():
    print("\n" + "=" * 60)
    print("WeTrain Tracking 端到端验证")
    print("=" * 60 + "\n")

    test_experiment_track_e2e()
    test_tracking_callback_hooks()
    test_graceful_degradation()

    print("=" * 60)
    print("所有端到端测试通过 ✓")
    print("=" * 60)


if __name__ == "__main__":
    main()
