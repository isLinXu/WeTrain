# 后端能力契约与框架无关 LR 绑定

基线 `45cc940`；能力与绑定提交 `6e69fd8`，恢复/记忆 provider 补齐提交 `094ae32`。本批推进[通用 Agent 训练目标](../plans/agent-driven-training-acceptance.md)中的后端扩展机制：把“允许提案”“有原生执行目标”和“写入已验证”区分开，并让不暴露 PyTorch param_groups 的训练循环接入相同 LR 治理路径。

## 能力与执行

- 新增公开 `ActionCapability`、`BackendCapabilities`、`LearningRateBinding`、`UnsupportedActionError`。能力 profile 有 schema_version=1，可序列化，声明循环/checkpoint 所有权、动作、原生目标、拒绝原因与验证方式；别名归一化，重复/无效声明拒绝。
- foreign profile 根据当前 optimizer、LR binding、trainer_args、hook、safe_actions 和写入开关动态生成。未绑定目标时不把 graph-only 更新当作原生修改；后续绑定 optimizer 后能力随之更新。
- 编排器在审批和记账前检查声明动作，MutationHandler 在实际 mutation 前再次检查，覆盖复合动作；恢复与记忆的 RuntimeMutationProvider 入口同样检查能力。custom backend 可提供 `control_capabilities()` 使用同一检查入口。Agent 可从 diagnostics 读取 profile；能力不替代 InterventionPolicy 或人工审批。
- LR binding 使用调用方的 read/write 函数，保持外部训练循环与原生状态所有权。写入要求有限非负值，随后按相对容差 1e-6、绝对容差 0 读回校验。无效写入、读回不一致或异常阻止 checkpoint 发布，并沿用 foreign 失败锁定与框架恢复契约。
- stop 是 cooperative 能力，调用方仍须尊重 should_stop。原生 checkpoint 由框架恢复。注册任意 hook 不会开放 optimizer/model replacement。finish 可运行报告/记忆策略，但禁用没有后续训练步同步的原生写入。
- profile 纳入 foreign 跨 rank 写回契约比较；各 rank 必须声明一致的执行目标。回调名称和 profile 相同并不能证明任意 Python callback 的实现等价。

## 实际验证

新增 **23 项回归**，收集总数 **1208**。Python 3.10 / Torch 2.10 CPU 的相关组 **67 passed**，包括已有真实双进程 Gloo foreign 协议回归。最低 Python 类型检查覆盖 **150 个源码单元**，通过。

新增示例 [framework_neutral_training.py](../../examples/framework_neutral_training.py)使用纯 Python 标量模型的真实解析梯度与 SGD。原生循环拥有每一步更新，Agent 只通过 LR binding 写回。原生三步得到 `.8³=.512`；Agent 在首步后将 LR 从 .1 调至 .05，得到 `.8×.9×.9=.648`。测试在 `python -S` 禁用 site-packages 的子进程中验证这两条轨迹与写入目标。它证明控制接口不要求 Torch optimizer，不证明该策略更优或已接入 TensorFlow/JAX。

其他回归覆盖：缺目标的动作在审批/计数前拒绝、观察模式不写入、能力不绕过政策预算、晚绑定 optimizer、组间 LR 比例、仅写 hook 的声明等级、非法原生读数、无效 writer、微小非零 LR 被写成零、阻止 checkpoint/重试，以及 custom backend 对实际复合 mutation 的拒绝。

最终完整开发门控退出 0：pytest **1199 passed、9 skipped、3 subtests passed**；foreign **12 passed、0 failed、9 skipped**，Ruff、类型检查与文档同步通过。日志见证据目录（历史记录未附）。foreign 验证脚本新增标量训练演示，并纳入能力测试与禁用 site-packages 的集成测试。

另从最终产品提交构建 wheel，在无 Torch/NumPy/FastAPI 的新 venv 中安装，验证核心导入、已安装包的 LR binding 与实际 SGD 更新、CLI help、pip check 全部通过；该结果独立于源码路径上的 `-S` 测试。

## 兼容性与持续缺口

- 没有 optimizer/binding/LR hook 的 foreign adapter 继续支持观察、停止信号和报告，但拒绝原生 LR 提案。非 LR 动作需要明确 allowlist 和已有原生参数/hook 契约。
- `readback` 只核验声明的标量，不能证明自定义训练器实际消耗了它；仅写 hook 与 trainer_args 标为 `declared`。接入方仍需以真实参数更新对照验证实际效果。
- 没有 `control_capabilities` 的既有 Managed backend 保留旧行为，本批没有将其全部迁移，也没有新增通用任意动作分派器或新型 Trainer。
- 没有新做 TensorFlow/JAX 真实框架、GPU/NCCL、多机或通用模型收益验证。已有 Gloo 证据不能外推到这些场景；LR binding 的新训练例为单进程。
- 本批不借新增能力关闭其他历史审计问题，仍有 **20 项（3 P1、17 P2）**。全模型可用的持续目标保持开放，后续补各后端能力声明、任务族矩阵、恢复与策略收益证据。
