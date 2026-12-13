# BERT + LoRA 微调详解：完整步骤与数学原理

> 本笔记配套同目录的代码与图示文件：
> - [bert_lora_finetune.py](file:///d:/learning/learning/deeplearning/Attention_is_all_you_need/bert/bert_lora_finetune.py)：从零手写 `LoRALinear`、注入 BERT `W_q/W_v`、三模式实测对照与 `merge_to_linear` 合并验证
> - [bert_model.py](file:///d:/learning/learning/deeplearning/Attention_is_all_you_need/bert/bert_model.py)：共享主干 `BERTEncoder`、`BertPooler` 与下游模型 `BERTForSequenceClassification`
> - 上一篇基础笔记：[BERT_预训练与微调详解.md](file:///d:/learning/learning/deeplearning/Attention_is_all_you_need/bert/BERT_预训练与微调详解.md)

---

## 一、为什么需要 LoRA？

全量微调（Full Fine-tuning）会更新 `BERTEncoder` 里的所有权重。对 1 亿参数的 BERT-Base 来说单卡还能扛得住，但换成 7B、30B 参数的大模型时，优化器（如 AdamW）需要为每个可训练参数额外保存梯度、一阶矩和二阶矩，显存占用瞬间飙升到上百 GB。

如果为了省显存直接把整个 `encoder` 冻结、只训最顶层的 `classifier`（线性探测，Linear Probing），在本仓库的影评样例里测试集准确率会从 `100.00%` 暴跌到 `41.67%`，因为预训练阶段 `<cls>` 学的是 NSP，并没有天然对下游情感分类线性可分。

**LoRA（Low-Rank Adaptation，低秩适配）** 走的是中间路线：锁死全部预训练原权重 $W_0$，只在关键线性层（如注意力里的 `W_q`、`W_v`）旁边并联一对极窄的可训练矩阵 $A$ 和 $B$。这样既不用给庞大主干存优化器状态，又能从网络内部重塑注意力聚焦方向，泛化效果往往能追平全量微调。

---

## 二、图一：LoRA 微调详细步骤全景

下面这张图按时间顺序拆解了 [bert_lora_finetune.py](file:///d:/learning/learning/deeplearning/Attention_is_all_you_need/bert/bert_lora_finetune.py) 从加载预训练主干到推理合并部署的 5 个完整步骤，并附带三种微调模式的实测结果对照：

![BERT + LoRA 微调详细步骤全景图](./bert_lora_workflow.svg)

> 高清 2x 位图版本：[bert_lora_workflow.png](./bert_lora_workflow.png)（适合插入 PPT 或课程报告）。

### 五步落地要点对照

1. **加载预训练主干 & 全局冻结（Step 1）**
   调用 `model.load_pretrained_backbone(...)` 装入 `encoder` 和 `pooler`，再遍历两者的所有参数设 `requires_grad = False`。先全冻再注入可以避免漏冻 `BERTEmbedding` 或 `LayerNorm`。
2. **定向注入 `LoRALinear`（Step 2）**
   调用 `inject_lora_to_bert(model, r=4, alpha=8.0)`，把每一层 `BertEncoderLayer` 中自注意力的 `W_q` 和 `W_v` 替换成 `LoRALinear`，`W_k`、`W_o`、`PositionWiseFFN` 保持冻结，下游新建的 `classifier` 保持可训。
3. **前向双路并行计算（Step 3）**
   输入张量 $x \in \mathbb{R}^{B \times L \times d_{\text{in}}}$ 同时走两条路：冻结主路算 $W_0 x + b$，旁路先降维到 $r$ 再升维回 $d_{\text{out}}$ 并乘缩放系数 $\frac{\alpha}{r}$，最后逐元素相加输出 $h$。
4. **反向传播与梯度分叉阻断（Step 4）**
   `loss.backward()` 执行时，冻结权重 $W_0$ 不计算权重梯度 $\frac{\partial L}{\partial W_0}$、也不占用优化器动量显存；但**对输入激活的梯度 $\frac{\partial L}{\partial x}$ 依然会穿过 $W_0$ 向浅层传递**，确保第 0 层的 LoRA 正常收到梯度。优化器只接管 `requires_grad=True` 的参数（本样例仅 1,634 / 47,330，占 **3.45%**）。
5. **推理前无损合并（Step 5）**
   在 `model.eval()` 模式下调用 `merge_lora_in_bert(model)`，直接把 $\frac{\alpha}{r}(BA)$ 加进原权重矩阵，还原成普通 `nn.Linear`。部署后零额外延迟、零额外显存。如果同一台机器需要同时服务多个下游任务，也可以选择不合并，显存里常驻 1 份冻结基座并按请求热插拔多份几 MB 的 LoRA 权重。

---

## 三、图二：LoRA 数学原理与核心推导

下面这张图把 LoRA 背后的 5 个核心数学问题逐一拆开，包括低秩分解压缩比、矩阵乘法结合律复杂度、反向传播链式法则与梯度死锁反例、缩放因子 $\frac{\alpha}{r}$ 以及推理合并的代数证明：

![LoRA 数学原理与核心推导图](./bert_lora_math.svg)

> 高清 2x 位图版本：[bert_lora_math.png](./bert_lora_math.png)。

### 五条数学原理精要

#### 1. 本征低秩假设与参数压缩

对于线性层原权重 $W_0 \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$，全量微调学习满秩增量 $\Delta W \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$；LoRA 约束增量为两个低秩矩阵的乘积：

$$\Delta W = \frac{\alpha}{r} B A, \quad B \in \mathbb{R}^{d_{\text{out}} \times r}, \quad A \in \mathbb{R}^{r \times d_{\text{in}}}, \quad r \ll \min(d_{\text{in}}, d_{\text{out}})$$

单层可训练参数占比为 $\frac{r(d_{\text{in}} + d_{\text{out}})}{d_{\text{in}} d_{\text{out}}}$（方阵时简化为 $\frac{2r}{d}$）：
- 本仓库微型 BERT（$d=48, r=4$）：单层从 `2,304` 降到 `384`（16.67%，整模型 3.45%）。
- 典型 7B/8B 大模型（$d=4096, r=8$）：单层从 `16,777,216` 降到 `65,536`（仅 **0.39%**，压缩 256 倍）。模型维度越大，低秩压缩的收益越显著。

#### 2. 矩阵乘法结合律与计算复杂度

PyTorch 的 `nn.Linear(d_in, d_out)` 内部按 `(d_out, d_in)` 存储权重，前向计算行向量乘积 $x W^\top + b$。在 `LoRALinear.forward` 中：

```python
lora_out = (lora_x @ self.lora_A.T) @ self.lora_B.T * self.scaling
```

记批次总词元数 $N = B \cdot L$：
- 按 `(x @ A.T) @ B.T` 结合：先将激活压到瓶颈维 $(N, r)$ 再升回 $(N, d_{\text{out}})$，乘加次数为 $N r (d_{\text{in}} + d_{\text{out}})$。当 $N=512, d=4096, r=8$ 时约 $3.35\times 10^7$ 次。
- 若写成 `x @ (B @ A).T`：先拼出 $(d_{\text{out}}, d_{\text{in}})$ 满维矩阵再乘 $x$，乘加次数退化为 $d_{\text{in}} d_{\text{out}}(r + N)$，同条件下约 $8.72\times 10^9$ 次，慢约 **260 倍**。

#### 3. 反向链式法则与非对称初始化（为什么不能 `A = B = 0`）

以单样本列向量记前向为 $h = W_0 x + b + s B(Ax)$（其中 $s = \alpha/r$），记上游梯度 $g = \frac{\partial L}{\partial h} \in \mathbb{R}^{d_{\text{out}}}$，由链式法则得三组偏导：

$$\frac{\partial L}{\partial B} = s \, g (Ax)^\top, \qquad \frac{\partial L}{\partial A} = s \, (B^\top g) x^\top, \qquad \frac{\partial L}{\partial x} = W_0^\top g + s \, A^\top B^\top g$$

直接代入三种初始化就能看出区别：
- **`A` 随机（Kaiming）、`B = 0`（标准 LoRA）**：Step 0 时 $BA = 0$（不破坏预训练起点）；因为 $Ax \neq 0$，所以 $\frac{\partial L}{\partial B} \neq 0$，Step 0 先更新 $B$；到了 Step 1 时 $B$ 已非零，立即唤醒 $\frac{\partial L}{\partial A} \neq 0$，此后 $A$、$B$ 协同更新。
- **`A = 0`、`B = 0`（梯度死锁反例）**：Step 0 时 $Ax = 0$ 且 $B^\top g = 0$，导致 $\frac{\partial L}{\partial B} = 0$ 且 $\frac{\partial L}{\partial A} = 0$，后续每一步梯度恒为 0，LoRA 旁路永久休眠。
- **`A` 随机、`B` 随机（起点偏移）**：Step 0 时 $BA \neq 0$，一上来给 $W_0$ 叠加随机矩阵扰动，在小标注数据集上容易震荡。

同时注意第三式 $\frac{\partial L}{\partial x}$：即便冻结 $W_0$ 不算 $\frac{\partial L}{\partial W_0}$，首项 $W_0^\top g$ 依然非零，这就是浅层 LoRA 依然能收到梯度的数学依据。

#### 4. 缩放因子 $s = \frac{\alpha}{r}$ 的尺度稳定性

乘积元素 $(BA)_{ij} = \sum_{k=1}^{r} B_{ik} A_{kj}$ 是 $r$ 项累加。增大秩 $r$ 会使求和幅值跟着变大；固定超参数 $\alpha$ 并除以 $r$，可以把旁路输出和梯度的量级稳住，调换不同 $r$ 时不必反复重扫学习率。工程里常见 $\alpha = r$ 或 $\alpha = 2r$（本仓库取 $r=4, \alpha=8.0, s=2.0$）；当 $r$ 很大（如 $r \ge 64$）时，rsLoRA 指出按方差规律改除以 $\sqrt{r}$ 更稳定。

#### 5. 推理合并的线性分配律证明

当模型切到 `eval()` 关闭 `lora_dropout` 后，主路和旁路都是纯线性算子，利用结合律和分配律可直接合并：

$$h = (W_0 x + b) + \frac{\alpha}{r} B(Ax) = \left(W_0 + \frac{\alpha}{r} B A\right) x + b = W_{\text{merged}} x + b$$

在 [bert_lora_finetune.py](file:///d:/learning/learning/deeplearning/Attention_is_all_you_need/bert/bert_lora_finetune.py) 的实测中，合并前后总参数量从 `47,330` 回到 `45,794`，4 条测试句的 `logits` 最大绝对误差仅为 **`2.38e-07`**（float32 浮点舍入级，数值等价）。注意：如果是 4-bit 量化模型（QLoRA），不能直接在 INT4 上硬加浮点 `B @ A`，通常需先反量化到 FP16/BF16 再合并。

---

## 四、同起点实测结果汇总

运行 `python Attention_is_all_you_need/bert/bert_lora_finetune.py` 的验证结果：

| 微调方式 | 可训参数 / 总参数 | 占比 | `W_q` 原权重变化 | 训练集准确率 | 测试集准确率 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 全量微调（Full） | 45,794 / 45,794 | 100.00% | 0.5000 | 100.00% | 100.00% |
| 冻结主干（Frozen） | 98 / 45,794 | 0.21% | 0.0000 | 50.00% | 41.67% |
| LoRA 微调（`W_q`, `W_v`, `r=4`） | 1,634 / 47,330 | 3.45% | 0.0000 | 100.00% | 100.00% |

为什么冻结主干失败（`41.67%`）而同样锁死主干原权重的 LoRA 却拿到 `100.00%`？因为冻结主干只能调整最顶层的线性分类超平面，改不了前面每一层注意力关注哪些词；而 LoRA 在 `W_q` 和 `W_v` 上开了低秩旁路，哪怕只改了 3.45% 的参数，也足以把 `<cls>` 的注意力重新聚焦到句中的情感形容词和动词上，从而把预训练阶段已经聚好类的词语义直接提炼出来。
