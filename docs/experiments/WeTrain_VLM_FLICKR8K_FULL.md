# WeTrain 在近全量 Flickr8k 上的 VLM 验证

本轮读取 Flickr8k 的 12 个原始 Parquet 分片，在文件字节级去重后取 **6,400 张训练图和 1,024 张留出图**，每张图使用一条人工描述。最终留出集排除了前两轮审计中出现过的全部训练与评估图像哈希。本轮内部训练和留出图哈希互斥。图像去重针对相同文件字节。[数据分片](https://huggingface.co/datasets/ariG23498/flickr8k/tree/main/data) · [上一轮对照](WeTrain_VLM_FLICKR8K_SCALE.md)

## 对照设计

SmolVLM2-500M-Video-Instruct 快照 `4cde9d208e19519c36917aa170fffc7e381aa0ad`，语言侧 Q/V 秩 4 LoRA，BF16，输入 256×256。单卡训练，AdamW，每批 4 张图，累积两批，共 800 次更新。两种子 2063、2081。优化训练描述 token 的 NLL，初始学习率为 0.0002。第一个种子另测只观测训练，与原生固定 LR 对照。

- 原生策略比较固定学习率和余弦退火，余弦终点设为 0.000025。
- 两个 Agent 策略共享 16 步日志间隔、长度为三条日志的损失窗口、2% 相对改善阈值、48 步冷却期和最多三次调节。上一轮的策略从第 64 步可减半，新增策略从第 400 步可将学习率乘以 0.8。新增策略同时改变时机和幅度，用于检验组合效果。
- 逐张留出图记录参考描述平均 token NLL，另记录该描述在留出集循环错配图上的 NLL。正确配对胜率以正确图片损失更低计胜。
- 方向差为策略减参照。95% 区间用 4,000 次 Bootstrap 对 512 个无序图像配对重采样，两个种子等权固定。它衡量留出图不确定性，训练种子仅有两个。该评估采用参考描述，自由生成质量仍待测量。

## 结果

| 策略 | 描述 NLL ↓ | 正确图文配对胜率 ↑ |
| --- | ---: | ---: |
| 预训练 | 4.9273 | 91.41% |
| 固定 LR | **2.2725** | 98.29% |
| 原生余弦 | 2.2985 | 97.90% |
| 原有在线降率 | 2.3552 | 97.66% |
| 晚降、轻降 | 2.2818 | **98.39%** |

共完成九次微调、7,200 次 optimizer 更新，另有一次预训练评估。只观测组的 800 步实际 LR、LoRA 参数 SHA-256、全部匹配与错配得分与原生固定组一致。四次在线对照各有三次获批写回，12 次均进入后续 optimizer 更新。原 Agent 在两个种子从第 225 和 193 步开始维持最低 LR，晚降、轻降组的首次调整为第 401 和 417 步。

原有在线策略比固定 LR 的 NLL 高 0.0827，95% 图像配对区间 [0.0754, 0.0898]。晚降、轻降相对原 Agent 降低 0.0735，区间 [−0.0797, −0.0673]，缩小了约 89% 的差距。它比余弦低 0.0167 [−0.0188, −0.0146]，比固定高 0.0092 [0.0077, 0.0108]。两个种子的 NLL 排序一致。晚降、轻降相对固定的配对胜率差为 +0.10 个百分点 [−0.10, +0.29]。本次支持后半程温和衰减的组合改动，具体由时机还是幅度贡献仍需单因素消融。47 项相关测试通过。

## 复现

延续 [首轮 VLM 环境](WeTrain_VLM_MILESTONE.md)，另需 PyArrow。设置 `SHARDS` 为从 00000 到 00011 的分片路径数组、`REPO` 与 `VLM_SNAPSHOT` 为绝对路径。下载文件内容、排除依据及划分的 SHA-256 保存在审计中。

```bash
cd /tmp
PYTHONPATH="$REPO/src" python "$REPO/scripts/verify_vlm_flickr.py" \
    --model "$VLM_SNAPSHOT" --out /tmp/wetrain-flickr8k-full \
    --train-size 6400 --test-size 1024 --batch-size 4 --accumulation 2 \
    --seeds 2063 2081 --gentle \
    --holdout-exclude-audit "$REPO/docs/audits/vlm_flickr8k.json" \
    --holdout-exclude-audit "$REPO/docs/audits/vlm_flickr8k_scale.json" "${SHARDS[@]}"
```

[训练验证脚本](../../scripts/verify_vlm_flickr.py) · 逐图与逐步运行审计（历史记录未附）
