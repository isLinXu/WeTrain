# Foreign DDP CPU 控制一致性验证

本记录补充[通用 Agent 训练目标](../plans/agent-driven-training-acceptance.md)中的分布式训练证据。测试 `tests/integration/test_foreign_batch_sync.py::test_ddp_agent_lr_matches_native_updates_and_rank_state` 在 Python 3.12.14、PyTorch 2.6.0+cu124 上启动两个 CPU Gloo 进程，用真实 `DistributedDataParallel` 模型和 SGD momentum 执行两次原生更新。

每个 rank 使用不同的本地小批次，DDP 负责梯度归约。Agent 只在 rank 0 决策：第一步完成后将 LR 从 `0.1` 调至 `0.02`；ForeignTrainerAdapter 将治理后的控制状态同步到另一 rank。测试再运行一条手工原生写回参考轨迹。

结果：两条轨迹的更新前 LR 都是 `[0.1, 0.02]`；最终模型权重、偏置与 SGD momentum 相同。两个 rank 的参数、LR、WeTrain step、停止结果及干预计数也逐字段一致；Agent 干预计数恰为一次，第二步返回停止信号并结束原生循环。单测通过 `17 passed`（全文件约 45 秒），并纳入 foreign 验证脚本。完整 `scripts/verify_foreign_trainers.py` 退出 0：17 项通过、0 项失败、7 项因可选依赖未安装而跳过；foreign 集成组 `24 passed, 1 deselected`。

可复现命令：

```bash
PYTHONPATH=src python -m pytest tests/integration/test_foreign_batch_sync.py -q -k ddp_agent_lr
```

该结果仅覆盖单机两进程 CPU Gloo、原始 PyTorch DDP 循环和合成小批次；不覆盖真实 HF/YOLO 分布式集成、GPU/NCCL、多机、分片引擎、原生 checkpoint 或数据游标恢复，也不证明模型质量收益。
