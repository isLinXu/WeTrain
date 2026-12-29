# WeTrain v0.1.1 发布说明

[English](RELEASE_NOTES.md) · [技术报告](arxiv_repro/paper/main.pdf) · [复现指南](arxiv_repro/README.zh-CN.md)

## 0.1.1 兼容性修复

- Python 3.10 下，影子分支达到异步超时上限时会正确记录为超时，便于与其他执行错误区分。
- TRL 回调的静态类型检查不再依赖可选的 Transformers。运行时可导入时仍继承原生 TrainerCallback，否则回退到 object。
- 仅测试环境有变化。JAX 与 Keras 测试补充 SciPy，TensorFlow CPU 2.20 测试固定 NumPy 2.2.6。运行时测试显式授权所需变更。基础安装依赖和默认干预权限保持不变。

WeTrain 为训练 Agent 提供提出、审核和记录干预的接口。通过 Bridge 接入后，原生框架继续管理优化器、分布式循环和检查点。初次接入建议先观察训练状态，再通过显式策略授权学习率变更。

安装并运行首个 CPU 演示。其余演示可通过 `wetrain demo --help` 查看。

```bash
python -m pip install --upgrade wetrain==0.1.1
python -m wetrain demo safety
```

## 本版内容

- 提供更新前门控和跨进程决策屏障。原生训练循环须在优化器状态改变前执行否决。
- 提供学习率提案审核、MCP 工具服务和训练事件回放。
- 同一份源码包含论文、19 个适配目标的契约检查、实验记录、逐题评分和核心表格复算脚本。其中 12 个目标采用代理负载，契约通过不能证明生产环境可用。
- 新增逐样本损失截断和焦点加权策略、控制台健康检查与多阈值回放。
- 新增 RLVR 门控预设和自适应 KL 与学习率控制器。[veRL 补充研究](docs/experiments/WeTrain_veRL_RLVR_Verification_2026-12-28.md) 使用 veRL 算法组件和 Hugging Face 采样。运行 **python scripts/summarize_verl_runs.py** 可离线复算 53 次完成记录，另有 2 次失败仅在报告中说明。

## 复现论文

项目支持 Python 3.10 及以上版本。建议在新的 Python 3.12 环境中进入仓库根目录执行以下命令。

```bash
python -m pip install -e ".[repro]"
python arxiv_repro/reproduce.py verify
python -m pip install torch
python arxiv_repro/reproduce.py cpu
python arxiv_repro/reproduce.py synthetic
```

依赖安装后，离线复算只读取本地记录。CPU 实验需要 Gloo 和本机网络回环，合成实验无需下载模型。结果保存在 `artifacts/report/`。双卡及云端训练队列默认仅预览，加入 `--execute` 才会启动。

## 如何理解实验结果

- AdamW 动量故障实验中，更新前否决和本地损失比检查均达到 79.61% 准确率，仅恢复权重为 31.95%。
- Apple MPS 上的 [SmolLM2-135M 复跑](arxiv_repro/archive/smollm2_mps_rerun.json)与归档的 16 项 AUROC、6 项检测指标一致。第 10 步综合严重度 AUROC 为 0.85，健康步骤误报率为 38%，不宜仅凭告警自动停止训练。排除生成耗时后，监测函数平均耗时原测为 0.2766 ms，复跑为 0.0286 ms。
- 在 64 道留出的 MATH-500 题目上，4B 课程路由组训练八步后平均高于 GRPO 5.99 个百分点，三个种子中有两个提升。本版从归档评分复算这一结果，打包期间没有重新执行 A800 和云端训练。

## 发布范围

采用 MIT 许可证。发布快照不含开发历史，论文中的历史提交号用于追溯实验来源。私有检查点、API 密钥和完整远程轨迹均不随包提供。可选的腾讯云 LKEAP 示例从环境变量 `WETRAIN_LKEAP_API_KEY` 读取密钥。集成范围详见[支持矩阵](docs/integration-support-matrix.md)。
