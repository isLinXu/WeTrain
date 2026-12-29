# WeTrain 论文复现指南

[English](README.md) · [论文](paper/main.pdf) · [LaTeX](paper/main.tex) · [归档数据](archive/) · [文件校验值](SHA256SUMS)

在仓库根目录运行。建议使用 Python 3.12 虚拟环境。只需一份代码，不依赖历史提交或 Git 元数据。结果和完整日志保存在 `artifacts/report/<模式>/`。重复运行本地模式会更新该模式的输出，保留归档原件。

## 1. 离线复算论文结果

```bash
python -m pip install -e ".[repro]"
python arxiv_repro/reproduce.py verify
```

安装后只需 NumPy 和 Python 标准库。程序先校验输入摘要，再重建 runs.csv、items.csv 和 paired.json。校验失败会返回非零退出码。

| 位置 | 数据及方法 | 预期结果 |
|---|---|---|
| 表 6、8 | [决策和评分](archive/observations.json) → [提取](analysis/extract.py) → [表格核对](analysis/tables.py) | 72 次 SFT、16 次完成的 TRL，对照 32 行汇总。独立门控 3/3 次分歧，共享决策 0/3。严格组拒绝 23/33 次提案，其中高学习率组 19/19 |
| 表 10 A、B 和表 11 | [44 份逐题文件](cloud_runs/) → [配对分析](analysis/paired.py) | 4B +5.99 个百分点，题目级 p = 0.000809，事后 Holm 校正 0.002426。35B 低学习率 −0.52 个百分点，24 步单种子 +0.78 个百分点 |
| 图 2 和第 5 节 | [调度器记录](archive/schedulers.json) → [按种子检验](analysis/checks.py) | DDPM 对 cosine 的原始 p = 0.0390625，Holm 校正 0.1171875 |
| 第 5.2 节 | [门控对照](archive/gloo.json) 和[扩展性记录](archive/barrier_scaling/) | 1,008 次判定、756 次否决。每轮取较慢进程的耗时，简单归约和完整门控中位数为 105 和 438 微秒，硬件影响耗时 |

筛选池取自 MATH-500 测试集前缀。评测题索引 320–383 没有用于训练，但多次用于比较。每题生成两次，三个本地种子合计 384 条回答，按 64 道题配对。对差值进行双侧精确符号翻转，按题目重采样 20,000 次计算百分位区间，NumPy 种子为 42。三个种子中两个提升，按种子检验 p = 0.50。复算沿用已记录评分。Stage 1 另有两份 16 题的记录，不计入这 44 份。

```bash
python -m pip install reportlab
python arxiv_repro/reproduce.py figures
```

输出文件按论文图号排列。图 2、5 由归档数据重绘。图 1、3、4 复制论文中的矢量图。[图 1 源文件](analysis/architecture.html) 内嵌标志，可离线查看。使用 Chromium 打印时采用 CSS 页面尺寸、背景图形且关闭页眉页脚。运行 `cd arxiv_repro/paper && tectonic main.tex` 可以编译论文。

## 2. 在本机重新实验

```bash
python -m pip install torch
python arxiv_repro/reproduce.py cpu
python arxiv_repro/reproduce.py p2
python arxiv_repro/reproduce.py synthetic
python arxiv_repro/reproduce.py schedulers
```

- **cpu** 需要支持 Gloo 的 PyTorch 和本机 TCP 回环。运行 19 个契约检查、真实 MCP 子进程的 100 个受控案例、ICVL 梯度检查、双进程判定对照及 F1/F3/F4 故障实验。F1a 原记录中，更新前否决准确率 79.61%，仅恢复权重为 31.95%。F3/F4 核验优化器状态摘要。无需模型下载或远程账号。
- **p2** 运行跳步基线、耗时和 Brier 检查。**schedulers** 新跑 DDPM、ViT 和阈值扫描，优先用 MPS，否则用 CPU。默认读取归档 SmolLM2 结果，指定 `--rerun-smol` 才重新训练这一项。本次 MPS 重跑的三项汇总与归档相同。CPU 上完整 ViT 准确率为 95.03%，原 MPS 为 95.52%。
- **synthetic** 无需下载模型，分别用五个种子运行稀疏与均衡奖励实验。历史名称 `active` 表示允许门控激活。论文中十次运行的 α 均为零。
- **critic** 运行 SmolLM2 退化监测和合成信用分配实验。另装 Transformers，并将 `MATH500_FILE` 指向 HuggingFaceH4/MATH-500 的本地 test.jsonl，`SMOLLM2_DIR` 指向 HuggingFaceTB/SmolLM2-135M 的模型目录。也支持默认 HF 缓存里唯一匹配的快照。`schedulers --rerun-smol` 共用这些输入。
- 用 `PYTHONPATH=src python scripts/benchmark_all_19_frameworks_live.py` 运行 12 类代理任务，不代表实测原生多机环境。用 `PYTHONPATH=src python scripts/benchmark_control_plane_overhead.py --steps 5000` 测量控制逻辑耗时。

图 1 的 19 个目标见 [契约记录](archive/adapter_contracts.json)。L4 指共用测试，Gloo 不计入适配器总数。TRL 的本地 DPO 代理与双卡 GRPO 实验属于同一目标。表 7 的原始合成循环均值为 1.1514 ms。[发布版 CPU 复跑](archive/control_plane_5000_cpu.json)使用 Python 3.12.16 在 macOS arm64 上执行 5,000 步，均值为 1.5495 ms。两次计时均含 JSONL 日志，不含分布式通信、KL 预计算和检查点。

## 3. 预览双卡及远程训练

```bash
python arxiv_repro/queues.py trl
python arxiv_repro/queues.py sft
python arxiv_repro/queues.py clamp
python arxiv_repro/queues.py 4b
```

加上 `--execute` 才会执行。每次重复请指定新的 `--output /绝对路径/运行目录`，同一轮 trl、sft 和 clamp 共用一个根目录。默认根目录为 `artifacts/report/training/`。三个旧 Shell 入口也默认只预览。程序拒绝重复启动已有标记的队列，完整保留日志和检查点，请预留空间。

**本地双卡。** 另建 Linux 环境，使用两张支持 BF16 的 GPU。原实验为两张 A800 80GB、PyTorch 2.12.0+cu130、TRL 1.9.0、Transformers 5.24.1 和 Accelerate 1.16.0。先安装适配的 CUDA PyTorch，再执行 `python -m pip install -e ".[repro]" datasets trl==1.9.0 transformers==5.24.1 accelerate==1.16.0`。openai/gsm8k 的 main 配置需要可用的缓存或网络。SFT_MODEL、AGENT_MODEL 默认值分别是 Qwen/Qwen2.5-0.5B-Instruct 和 Qwen/Qwen2.5-7B-Instruct，可改为绝对目录。按顺序运行三条队列，SFT 控制器需要本机 8001 端口。

TRL 包含一次基线评测和 17 次尝试。未门控 NaN 组如失败，后续任务继续，最后返回非零状态。请依据保存的 stderr 判断原因。SFT 原始组 60 次，渐进恢复追加 12 次。三组运行后，可执行 `python arxiv_repro/analysis/extract.py artifacts/report/training` 在当前目录提取与原文可比的 88 次记录。未门控 NaN 对照即使成功也单列，不进入这 88 次。用 `python arxiv_repro/analysis/export_runs.py artifacts/report/training > observations.json` 导出限字段数据，公开前仍需审查。

**PyTRIO。** 4b 队列需要 PyTorch、Transformers、兼容的 PyTRIO SDK、本人服务授权、模型权限及付费算力。默认关闭 SwanLab，重新训练 critic，共用 `artifacts/icvl_cache` 筛选缓存。三个种子结束后自动生成新的配对结果。远程采样没有显式设置种子，历史私有检查点和特定 SDK 补丁未随包发布。后端、分词器和模型变化均会影响结果。请勿提交凭据、原始日志或权重。

## 来源和边界

[论文中的修订标识](README.md#provenance-and-limits)仅用于追溯。73bab07 提供代理基准、ICVL、控制 CLI 和演示。5320394 提供审计脚本、评测记录及扩展训练器。f21a287 提供当前包结构、TRL 和外环驱动。整合版保留非有限值适配器修复，历史双卡实验直接调用屏障。旧失败日志、完整远程轨迹、生成文本及私有模型检查点未公开。表 9 和表 10C 的探索性结果只提供报告和运行编号。旧版通用 McNemar 工具不参与本文精确符号翻转计算。
