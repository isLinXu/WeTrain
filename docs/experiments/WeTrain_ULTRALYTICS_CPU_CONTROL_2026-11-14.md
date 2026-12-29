# Ultralytics YOLO CPU 控制验证

本记录补充[通用 Agent 训练目标](../plans/agent-driven-training-acceptance.md)中的真实框架证据。验证使用 Ultralytics 8.4.213、PyTorch 2.6.0+cu124、Python 3.12.14，在 CPU 上运行；不下载模型权重或数据。

测试 `tests/integration/test_foreign_framework_e2e.py::test_real_ultralytics_yolo_lr_and_stop_match_native_references[cpu]` 使用包内 `yolo26n.yaml` 随机初始化模型，并现场生成 64×64 的本地检测训练/验证图片与标签，运行两轮 SGD。它比较四种轨迹：原生基线、WeTrain 观察模式、Agent LR 干预、手工原生 LR 对照，并验证 Agent stop 与原生 stop。

- 原生基线与观察模式均使用 LR `0.01 → 0.0075`，最终模型参数逐张量一致。
- Agent 在第一个 epoch 观察后请求 LR `0.0025`。Ultralytics 在下一轮调用 `LambdaLR.step()`，所以只改 optimizer param groups 会被原生 scheduler 覆盖。适配器现在同步 scheduler base rates，使下一批真实更新使用 `0.0025`；该 LR 轨迹和手工原生对照 `0.01 → 0.0025` 一致，最终模型参数逐张量一致。
- 训练结束后的 best-checkpoint final evaluation 也会触发 `on_fit_epoch_end`。适配器只接受由 `on_train_epoch_start` 标记的实际训练周期，因此该回调不会额外推进 WeTrain step 或再次运行 Agent；两轮训练的 sidecar step 保持为 2。

验证结果：真实 Ultralytics CPU 测试 `1 passed`（约 13 秒）；对应 YOLO 单元与模拟集成回归 `7 passed`，包含不支持 scheduler 的失败锁定用例。完整 `scripts/verify_foreign_trainers.py` 在该环境退出 0：`17 passed, 0 failed, 7 skipped`；可选 TRL、Unsloth、MS-Swift、DeepSpeed 检查因依赖未安装而跳过。Ruff、目标文件 mypy 与 README 同步检查通过。未安装可选 `ultralytics` 的环境会跳过真实框架用例，模拟路径仍可单独运行。

同一对照也新增单卡 CUDA 参数（`[cuda]`），本机 NVIDIA GeForce RTX 4090 D 实测通过；版本与 CUDA 结果见[单设备 CUDA 控制证据](WeTrain_CUDA_CONTROL_2026-11-14.md)。

证据范围有限：随机初始化的小型检测模型、合成图片、单进程 CPU、两轮训练和上述固定版本。它验证控制写回实际进入后续原生更新，不证明检测质量收益，也不覆盖多 GPU/多进程、checkpoint 联合恢复或其他 scheduler 类型；不支持的 scheduler 结构会使写回失败并要求训练停止。单卡 CUDA 覆盖不代表 DDP 或 NCCL 支持。
