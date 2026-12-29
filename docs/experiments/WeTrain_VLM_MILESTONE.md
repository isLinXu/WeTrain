# VLM 微调里程碑

在单张 RTX 4090 D 上，用 Hugging Face Trainer 对缓存的 SmolVLM2-500M-Video-Instruct 进行 BF16 LoRA 微调。LoRA 仅作用于语言侧 Q/V 投影，共 409,600 个可训练参数。数据为 9 张合成颜色图训练、3 张不同色值的合成图验证。每条完整轨迹使用同一个种子和 6 次 AdamW 更新。图像处理限制为单张 512 像素输入，注意力使用 SDPA。

| 验收项 | 实测 |
| --- | --- |
| 原生训练与 WeTrain 只观测 | optimizer 消耗的学习率、最终 LoRA 参数 SHA-256 和验证 loss 一致 |
| 手工调度与 FrozenLRAgent | 6 步实际学习率一致，治理通过两次写回，最终参数摘要和验证 loss 一致 |
| 第 3 步中断并恢复 | Hugging Face 原生 checkpoint 配对 WeTrain sidecar，恢复后的实际学习率、最终参数摘要、验证 loss 和治理计数与连续运行一致 |
| 实时训练 loss 驱动 | AdaptiveLRAgent 写回两次，第 4、6 次更新分别开始使用 0.0001、0.00005 |

原生固定学习率、固定轨迹干预、实时反馈的末轮验证 loss 分别为 10.9660、11.3526 和 11.2443。这里记录了控制路径，也保留了实时干预相对固定学习率的负向结果。该结果来自单种子、合成数据和短预算，实际图文任务上的效果仍待验证。调度器使用倍率为 1 的 MultiplicativeLR，允许 Agent 写入的学习率跨步保留。恢复对照使用固定轨迹 Agent。

## 复现

实测环境为 PyTorch 2.10.0+cu128、Transformers 5.22.2、PEFT 0.22.0、num2words 0.5.14，并具备 CUDA、Accelerate 和 Pillow。模型快照为 `4cde9d208e19519c36917aa170fffc7e381aa0ad`。设置 `REPO` 为仓库绝对路径、`VLM_SNAPSHOT` 为本地模型快照。从临时目录执行可避免仓库下的本地数据目录与可选的 Hugging Face `datasets` 包同名。

```bash
cd /tmp
PYTHONPATH="$REPO/src" python "$REPO/scripts/verify_vlm_milestone.py" \
  --model "$VLM_SNAPSHOT" --out /tmp/wetrain-vlm-new
```

[验证脚本](../../scripts/verify_vlm_milestone.py) · 实际运行审计（历史记录未附）
