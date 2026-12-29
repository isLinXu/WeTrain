# Managed Torch RNG 恢复补强

本次在已有原生 checkpoint 与可选 `DataStateProvider` 上增加显式
`capture_rng_state=True`，用于保存 Python 全局 RNG、NumPy 全局 RNG（安装 NumPy
时）、PyTorch 进程 CPU RNG 和当前 Managed Torch 设备 RNG（CUDA 时）。恢复会先
校验所有 RNG payload，再恢复模型/优化器/数据状态并
重建 DataLoader iterator，最后写回 RNG，确保 iterator 初始化不会改变后续
dropout 等模型随机操作使用的状态。

该选项要求单进程，仅支持 CPU 与 CUDA。CPU 与 CUDA dropout 测试均验证恢复后的
下一次真实训练 step 与不中断路径逐位一致；另有 Python 与 NumPy 全局随机数恢复
测试，CUDA 测试在单卡 RTX 4090 上执行。旧 schema v1 的 Torch-only checkpoint
仍可读取，但不会补出未保存的 Python/NumPy 状态。它不覆盖独立创建的随机生成器
（如 `random.Random`、`numpy.random.Generator`、`torch.Generator`）、AMP scaler、
梯度累积或 rank-local 状态。默认 `DataStateProvider` 路径要求单进程、
`num_workers=0`。另有显式 `replay_worker_rng_state=True` 可恢复有限 map-style
loader 的 worker 全局 RNG，但只支持非 persistent worker、显式 CPU DataLoader
generator 和完整 epoch 边界；Runtime 会延后中间 checkpoint。Dataset 与
`worker_init_fn` 不能依赖未保存的 worker-local 状态或独立生成器。没有配置对应恢复选项的 checkpoint
与 runtime 不匹配时会在模型权重修改前报错。

另外，checkpoint 导出现在会先调用 provider 的 `validate_state_dict` 校验待写入
快照；无效状态不会被发布成一个后续无法恢复的 checkpoint。

验证：RNG 测试覆盖 Torch CPU/CUDA、Python、NumPy 状态恢复，随机 Dataset 与数据
游标联合恢复、单 spawn worker 的 epoch 边界重放与 Runtime checkpoint 延迟发布、
损坏状态预检及旧 schema 兼容；CPU 环境运行数据游标、原生
checkpoint 和 Torch resume 相关测试。CUDA 环境执行 dropout 恢复并比较下一步
loss、模型参数与优化器状态。Ruff 通过。
