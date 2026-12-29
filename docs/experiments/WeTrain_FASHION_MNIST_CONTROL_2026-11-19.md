# WeTrain 大样本图像分类实验 · 2026-11-19

**Fashion-MNIST 上，在匹配训练预算的五个评估种子中，优化后的学习率配置都降低了官方测试交叉熵，但平均分类准确率下降了 0.332 个百分点。** 把配置直接迁移到 MNIST 后，相对调好参的原生余弦退火没有稳定的优势。两份数据上，优化后的配置均在五个种子上胜过原版 Agent 配置的交叉熵。原版配置与优化配置之间同时改变了学习率和阈值，后文另列同起始 LR 对照。

## 实验规模和选择规则

两个数据集各有 60,000 张训练图和 10,000 张官方测试图。从每一类的训练图中确定性取出 600 张，形成 6,000 张验证集，其余 54,000 张用于梯度更新。输入为原生 28×28 灰度图，除以 255，无增强和预训练。每次运行从头训练同一 238,042 参数 CNN，两层卷积、BatchNorm、ReLU 和全连接分类头。每轮遍历所有训练样本，batch 512，含最后一批，训练 16 轮，每次 1,696 个真实 SGD 更新。GPU 为 RTX 4090 D，使用确定性 PyTorch 2.5.1+cu124、torchvision 0.20.1+cu124、Python 3.12.3。框架持有 optimizer 和循环，WeTrain 在每轮验证后才有机会改变下一轮的学习率。

主指标预设为测试交叉熵，准确率为第二指标。全部超参数根据 Fashion-MNIST 验证集的最后一轮交叉熵选择。选好后锁定，并在两个官方测试集上各用五个新种子配对比较。MNIST 使用迁移后的所有配置，包括原生对照；只用它自己的验证集作训练期间的观测。区间是同一测试集上五个配对种子差值的均值 t 区间，仅描述初始化及训练样本顺序带来的波动。

### 优化发生在何处

1. 初始实验比较固定 LR、CosineAnnealingLR、ReduceLROnPlateau 与原版 AdaptiveLRAgent。每个策略分别在 0.03、0.1 中选初始 LR，调参种子 17、31。验证交叉熵分别为 0.30602、0.24931、0.27455、0.26711。原版 Agent 两次运行首次消费新 LR 分别在第 10 和第 11 轮。
2. 在 Agent 增加可选的相对改善阈值。若方向为最小化，窗口改善量为首值减末值。当它不超过 `min_delta × abs(窗口首值)` 时，Agent 可请求降率；方向为最大化时改善量反向计算。默认绝对阈值和既有 checkpoint 格式继续支持。Python 和 REST 均可配置，新配置照常受治理约束。[实现](../../src/wetrain/agents/training.py) · [API](../API_REFERENCE.md)
3. 对新模式、调好的旧绝对阈值、原生相对阈值平台期、原生余弦各比较六个配置，每配置两个调参种子。选中的相对配置为 LR=0.1、窗口 3、阈值 0.15，旧绝对模式为 LR=0.1、阈值 0.045。两者均以 0.24411 验证交叉熵入选。最好的原生候选是 LR=0.075 的余弦退火，验证交叉熵 0.24655。Agent 每次减半、下限为初始 LR 的 1/16、冷却两轮、最多四次。余弦允许每轮原生调整。原生平台期和原始 Agent 也保留在开发记录中。
4. 确认阶段使用种子 151、157、163、167、173。相同种子、相同数据集的各组共享模型初始化和批次顺序。在不重新选择策略的消融中，再跑了相同起始 LR 的原版 Agent、原生余弦和一条冻结的调度。冻结调度取自开发种子 17 的相对阈值 Agent，完全脱离评估种子的验证指标。另在每个数据集的种子 173 上做原生精确重放和指标量纲检查。

## 官方测试集

| 数据集 | 策略 | 交叉熵，越低越好 | 准确率 |
|---|---|---:|---:|
| Fashion-MNIST | 原生余弦，独立调参 | 0.27449 | 91.314% |
| | 原版 Agent，默认阈值 | 0.26973 | 91.062% |
| | 调参后的绝对阈值 Agent | 0.26579 | 91.080% |
| | 相对阈值 Agent | **0.26349** | 90.982% |
| MNIST | 原生余弦，迁移配置 | **0.02785** | 99.102% |
| | 原版 Agent，默认阈值 | 0.03053 | 98.992% |
| | 调参后的绝对阈值 Agent | 0.02794 | 99.044% |
| | 相对阈值 Agent | 0.02817 | 99.064% |

Fashion-MNIST 中，相对阈值 Agent 减原生余弦的平均交叉熵差为 −0.01099，95% 配对区间 [−0.01724, −0.00475]。相对调好的绝对阈值，仅为 −0.00230，区间 [−0.00651, +0.00191]。MNIST 中，相对原生余弦的差为 +0.00032，区间 [−0.00144, +0.00208]，相对原版 Agent 的差为 −0.00235，区间 [−0.00428, −0.00042]。交叉熵评价给真实类别分配的概率，准确率只取最高概率类别；本轮可报告概率预测损失改善，不能据此声称识别正确的图片更多。

## 控制与归因

把起始 LR 都设为 0.1 后，Fashion-MNIST 的原生余弦、原版 Agent 与相对阈值 Agent 的平均测试交叉熵分别是 0.27396、0.28470、0.26349。MNIST 上相应值为 0.02861、0.02833、0.02817。Fashion-MNIST 的优势在控制起始 LR 后仍存在；调好的旧绝对阈值也取得了接近的结果。

开发种子 17 提供了一条可直接复用的调度：第 1–4 轮用 0.1，第 5–6 轮用 0.05，第 7–8 轮用 0.025，第 9–10 轮用 0.0125，第 11–16 轮用 0.00625。跨五个新种子固定使用这条调度，Fashion-MNIST 得到 0.26254，MNIST 得到 0.02768。在线相对阈值 Agent 减冻结调度的交叉熵差分别为 +0.00095 [−0.00196, +0.00387] 与 +0.00050 [−0.00003, +0.00102]。这支持用 WeTrain 在开发阶段找候选调度，当前证据不足以断言每次重新在线决策能额外改善泛化。冻结结果只针对这套网络、优化器和训练预算。

把报告给控制面的损失乘以 100，同时保持模型求导所用损失、优化器和数据不变。相对阈值在两份数据的种子 173 上均得到逐轮完全相同的 LR、验证指标、测试指标，以及模型参数与 SGD momentum 哈希。调好参的绝对阈值在两份数据上都改变了轨迹。再用原生循环逐轮重放同种子 Agent 的 LR，也在两份数据均精确匹配。相对阈值的直接工程收益是对正比例指标换算的稳定性。

## 复现

仓库根目录下，准备包含各自四个官方 IDX gzip 文件的两个目录。脚本以 torchvision 对相应数据集登记的 MD5 验证每个读入文件。Fashion-MNIST 原始训练图取自发布者仓库，余下文件亦匹配官方校验值。MNIST 使用公开镜像。此次抽查本地 COCO 的 12 张随机训练图均为常色，故本报告所有质量数字均来自上述两个图像分类基准。[Fashion-MNIST 文件](https://github.com/zalandoresearch/fashion-mnist/tree/master/data/fashion) · [MNIST 文件索引](https://ossci-datasets.s3.amazonaws.com/mnist/)

```bash
export PYTHONPATH=src
python scripts/validate_fashion_control.py develop --data "$FASHION_DIR" --output /tmp/fashion-dev.json
python scripts/validate_fashion_control.py refine --data "$FASHION_DIR" --development /tmp/fashion-dev.json --output /tmp/fashion-refined.json
for phase in confirm ablate; do
  python scripts/validate_fashion_control.py "$phase" --data "$FASHION_DIR" --development /tmp/fashion-refined.json --output "/tmp/fashion-$phase.json"
  python scripts/validate_fashion_control.py "$phase" --dataset mnist --data "$MNIST_DIR" --development /tmp/fashion-refined.json --output "/tmp/mnist-$phase.json"
done
```

[实验代码](../../scripts/validate_fashion_control.py) · 开发阶段（历史记录未附） · 阈值调优（历史记录未附） · Fashion-MNIST 确认（历史记录未附） · MNIST 迁移（历史记录未附） · Fashion-MNIST 消融（历史记录未附） · MNIST 消融（历史记录未附）

总计 136 次真实训练、230,656 个 SGD 更新。开发 16 次，调优另执行 44 次并复用四条余弦记录，两个数据集各执行 20 次确认、一次原生重放、两次量纲检查和 15 次消融。不含开发脚本的合成输入冒烟。基线为 HEAD `17dd738` 加当时工作区改动。快速 pytest 为 1,450 通过、8 跳过、1 未选中，PyTorch 环境的原生契约、自适应 LR 与执行规格测试 11 项通过。所改 Python 文件 Ruff 通过。仓库整体静态门仍有既有动作契约重构的 2 项 Ruff 和 15 项 mypy 错误。
