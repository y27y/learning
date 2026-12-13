# BERT 预训练与微调详解（衔接 Transformer 架构）

> 本笔记配套同目录下的两个纯 PyTorch 文件：
> - [bert_model.py](file:///d:/learning/learning/deeplearning/Attention_is_all_you_need/bert/bert_model.py)：共享主干、预训练模型与下游微调模型定义
> - [pretrain_and_finetune.py](file:///d:/learning/learning/deeplearning/Attention_is_all_you_need/bert/pretrain_and_finetune.py)：完整串联“阶段一：自监督预训练”与“阶段二：情感分类微调”的端到端样例

---

## 一、为什么要有“预训练 + 微调”两阶段？

在之前学过的 CNN、RNN 和机器翻译 Transformer 中，每做一个新任务，模型参数都是**随机初始化、从零开始监督训练**的。在自然语言处理（Natural Language Processing, NLP）里，这种做法有一个明显瓶颈：

- **无标注文本极其丰富**（网页、百科、书籍、评论几乎无限）；
- **人工标注数据极其昂贵**（情感标签、实体标注、问答对往往只有几百到几万条）。

如果每个小任务都从零训练一个深层 Transformer，模型还没学会“英语/汉语的语法与词义”，就先在少量标注样本上过拟合了。

**BERT（Bidirectional Encoder Representations from Transformers，基于 Transformer 的双向编码器表示）** 的核心思路是把学习拆成两步：

1. **阶段一：预训练（Pre-training）**
   在海量**无标注**文本上设计自监督任务（不需要人工贴标签，文本本身就能构造监督信号），逼迫模型学会通用的双向上下文语义表示。
2. **阶段二：微调（Fine-tuning）**
   保存预训练好的主干权重，**扔掉预训练任务头**，在主干顶部接一个极轻量的下游任务输出层（往往只需一层 `nn.Linear`），再用少量**有标注**的下游数据、配较小的学习率，**端到端联合更新主干与新输出层的全部参数**。

---

## 二、从 Transformer 到 BERT：全景架构与 5 处变化

下面这张全景示意图同时展示了 **BERT 阶段一预训练与阶段二微调的整体结构、权重迁移路径、`BERTEmbedding` 与 `BertEncoderLayer` 内部细节、关键张量形状以及四类常见下游任务的换头方式**（与同目录 `bert_model.py` 模块名一一对应）：

![BERT 预训练与微调全景示意图](./bert_pretrain_finetune_arch.svg)

> 高清位图版本同目录亦已导出：[bert_pretrain_finetune_arch.png](./bert_pretrain_finetune_arch.png)（适合直接插入 PPT 或 Word 报告）。

刚学完标准 Transformer（Encoder-Decoder）时，也可以对照下面这张精简流程图快速把握模块去向：

```mermaid
flowchart LR
    subgraph Pretrain["阶段一：预训练 BERTForPreTraining"]
        direction TB
        P_IN["句对输入: <cls> 句A <sep> 句B <sep><br/>含 15% <mask> 替换"]
        P_EMB["BERTEmbedding<br/>Token + Segment + 可学习 Position"]
        P_ENC["BERTEncoder<br/>N 层双向 Transformer Encoder<br/>（无因果掩码 + GELU）"]
        P_POOL["BertPooler<br/>取第 0 位 <cls> -> Linear + Tanh"]
        P_MLM["MaskLMHead<br/>仅抽取被遮挡位置 -> 预测原词"]
        P_NSP["NSP Head<br/>Linear(d_model, 2) -> 判断是否下一句"]

        P_IN --> P_EMB --> P_ENC
        P_ENC --> P_MLM
        P_ENC --> P_POOL --> P_NSP
    end

    subgraph Finetune["阶段二：微调 BERTForSequenceClassification"]
        direction TB
        F_IN["单句输入: <cls> 评论句子 <sep><br/>无 <mask>, segments 全为 0"]
        F_EMB["BERTEmbedding<br/>加载预训练权重"]
        F_ENC["BERTEncoder<br/>加载预训练权重"]
        F_POOL["BertPooler<br/>加载预训练权重"]
        F_CLS["新接分类头 Classifier<br/>Dropout + Linear(d_model, 2)<br/>随机初始化"]

        F_IN --> F_EMB --> F_ENC --> F_POOL --> F_CLS
    end

    P_ENC -. "保存并迁移权重<br/>encoder + pooler<br/>（丢弃 MLM/NSP 头）" .-> F_ENC
```

对照原始 Transformer，核心变化只有 5 点：

| 对比维度 | 原始 Transformer | BERT | 为什么要这样改 |
| :--- | :--- | :--- | :--- |
| **整体架构** | Encoder + Decoder | **仅保留 Encoder** | BERT 专注双向上下文语义理解，不做自回归生成 |
| **注意力掩码** | Decoder 需要因果掩码 + Padding 掩码 | **仅需 Padding 掩码** | 每个有效词元都能同时看到左侧和右侧全部上下文 |
| **输入嵌入** | $\text{TokenEmb}\times\sqrt{d_{\text{model}}} + \text{固定 sin/cos 位置编码}$ | $\text{TokenEmb} + \text{SegmentEmb} + \text{可学习 PosEmb}$ 后接 `LayerNorm + Dropout` | 需要段嵌入区分句 A/B；可学习位置编码在大数据下更灵活（代价是长度受限于 `max_len`） |
| **FFN 激活函数** | `ReLU` | 高斯误差线性单元（Gaussian Error Linear Unit, `GELU`） | 在 0 附近更平滑，语言模型实践中表现更稳定 |
| **特殊词元** | `<bos>`, `<eos>`, `<pad>`, `<unk>` | `<cls>`, `<sep>`, `<mask>`, `<pad>`, `<unk>` | 支撑句首汇总（`<cls>`）、句对分隔（`<sep>`）和完形填空（`<mask>`） |

> [!NOTE]
> 在 [bert_model.py](file:///d:/learning/learning/deeplearning/Attention_is_all_you_need/bert/bert_model.py) 中，我们没有直接调用黑盒的 `nn.TransformerEncoder`，而是手写展开了 `MultiHeadSelfAttention` 和 `BertEncoderLayer`。这样你可以直观看到张量形状从 $(B, L, d_{\text{model}}) \to (B, H, L, d_h)$ 的拆分，以及 `key_padding_mask` 从 $(B, L)$ 扩维为 $(B, 1, 1, L)$ 屏蔽 `<pad>` 列的广播过程。

---

## 三、阶段一：自监督预训练详解

### 1. 输入格式与段索引（`get_tokens_and_segments`）

BERT 用一套统一的输入格式同时兼容单句和句对任务：

- **单句输入**（常见于微调）：
  $$\text{tokens} = [\text{<cls>}, a_1, a_2, \dots, a_m, \text{<sep>}], \quad \text{segments} = [0, 0, \dots, 0]$$
- **句对输入**（常见于预训练 NSP、自然语言推理）：
  $$\text{tokens} = [\text{<cls>}, a_1, \dots, a_m, \text{<sep>}, b_1, \dots, b_n, \text{<sep>}], \quad \text{segments} = [\underbrace{0,\dots,0}_{m+2}, \underbrace{1,\dots,1}_{n+1}]$$

一个批次中不同样本长度不同，末尾用 `<pad>` 补齐到同一长度 $L$；在注意力计算中，令 `key_padding_mask = (tokens == pad_idx)`（`True` 表示填充位），在 `softmax` 之前把对应列的分数设为 $-\infty$，防止有效词元把注意力分给无意义的 `<pad>`。

### 2. 任务一：掩码语言模型（Masked Language Modeling, MLM）

#### 为什么不能直接做“预测下一个词”？
如果模型是单向的（如 GPT 或 RNN），第 $t$ 步看不到后面的词，预测第 $t+1$ 步是合理的；但 BERT 是**双向自注意力**，如果不遮挡，每个位置都能直接看见自己和后面所有词，预测目标会退化成恒等映射（信息泄露）。

因此 BERT 采用“完形填空”式的 **MLM**：在每条序列中随机抽取约 **15%** 的非特殊词元位置作为待预测目标。

#### 为什么选中这 15% 后要按 `80% / 10% / 10%` 替换？
这是初学者最常问的问题。如果 100% 都替换成 `<mask>`，会产生**预训练与微调的输入分布不一致**：微调阶段输入里根本没有 `<mask>` 词元，模型可能会养成“只在见到 `<mask>` 时才认真结合上下文、见到普通词就只靠词嵌入偷懒”的坏习惯。

因此原论文（以及 `pretrain_and_finetune.py` 中的 `mask_tokens_for_mlm`）对选中的每个位置按如下概率处理：
- **80%** 替换为 `<mask>`：迫使模型根据左右上下文猜原词；
- **10%** 替换为词表中的随机词：迫使模型学会纠错，不能盲信当前位置看到的词；
- **10%** 保持原词不变：让模型在没有 `<mask>` 提示时也能维持良好的双向上下文表征。

> [!TIP]
> 在 [pretrain_and_finetune.py](file:///d:/learning/learning/deeplearning/Attention_is_all_you_need/bert/pretrain_and_finetune.py) 的 `BERTPretrainDataset.__getitem__` 中，我们在每次取样时实时随机掩码（即 **动态掩码, Dynamic Masking**）。相比原版 BERT 预先生成固定的静态掩码，动态掩码让同一句子在不同 epoch 遮住不同位置，既更省内存又有数据增强效果。

#### 张量形状与损失计算推导
设批次大小为 $B$，序列长度为 $L$，每条样本最多预测 $K = \text{max\_pred\_len}$ 个位置，词表大小为 $V$：

1. 编码器输出全部位置表示：$\mathbf{H} \in \mathbb{R}^{B \times L \times d_{\text{model}}}$；
2. 给定待预测位置索引 `pred_positions` $\in \mathbb{Z}^{B \times K}$，用 PyTorch 二维高级索引广播：
   ```python
   batch_idx = torch.arange(batch_size, device=encoded_x.device).unsqueeze(1)  # (B, 1)
   masked_x = encoded_x[batch_idx, pred_positions]                            # (B, K, d_model)
   ```
   其含义是精确取出 $\text{masked\_x}[b, k, :] = \mathbf{H}[b, \text{pred\_positions}[b, k], :]$；
3. 经过 `MaskLMHead`（`Linear -> GELU -> LayerNorm -> Linear(V)`）输出 logits：$\hat{\mathbf{Y}}_{\text{MLM}} \in \mathbb{R}^{B \times K \times V}$；
4. 不同样本的真实掩码个数可能小于 $K$，补齐的无效槽位把标签设为 `-100`。PyTorch 的 `nn.CrossEntropyLoss(ignore_index=-100)` 会自动忽略所有标签为 `-100` 的位置，只对有效掩码位置求平均交叉熵：
   $$\mathcal{L}_{\text{MLM}} = -\frac{1}{|\mathcal{M}|} \sum_{(b,k) \in \mathcal{M}} \log \frac{\exp\left(\hat{y}_{b,k,y_{b,k}}\right)}{\sum_{v=1}^{V} \exp\left(\hat{y}_{b,k,v}\right)}$$
   其中 $\mathcal{M}$ 是当前批次中所有标签不为 `-100` 的有效预测位置集合。

### 3. 任务二：下一句预测（Next Sentence Prediction, NSP）

为了学习**句子与句子之间的逻辑关系**，预训练时按 50% / 50% 构造句对：
- **正样本（`is_next = 1`）**：同一段落中紧挨着的下一句；
- **负样本（`is_next = 0`）**：从其他段落中随机抽取的句子。

模型取出第 0 位 `<cls>` 的隐状态 $\mathbf{h}_{\text{cls}} = \mathbf{H}[:, 0, :] \in \mathbb{R}^{B \times d_{\text{model}}}$，经过 `BertPooler`（$\tanh(\mathbf{W}_p \mathbf{h}_{\text{cls}} + \mathbf{b}_p)$）和二分类线性层得到 $\hat{\mathbf{Y}}_{\text{NSP}} \in \mathbb{R}^{B \times 2}$，计算二分类交叉熵 $\mathcal{L}_{\text{NSP}}$。

最终，预训练阶段优化的是两项任务之和：
$$\mathcal{L}_{\text{pretrain}} = \mathcal{L}_{\text{MLM}} + \mathcal{L}_{\text{NSP}}$$

> [!NOTE]
> **延伸思考**：后续工作（如 RoBERTa）发现，如果负样本直接从完全不同主题的文档中随机抽取，NSP 任务会偏简单（模型光看主题词是否一致就能猜对），移除 NSP 后在很多任务上反而效果更好。不过理解 NSP 对掌握 `<cls>` 句级表示和 `BertPooler` 的来历非常关键。

---

## 四、阶段二：下游任务微调详解

### 1. 权重迁移：保留什么、丢弃什么、新建什么？

对照 `bert_model.py` 中的 `BERTForPreTraining.save_backbone()` 和 `BERTForSequenceClassification.load_pretrained_backbone()`：

| 模块 | 预训练阶段 | 微调阶段去向 | 参数状态 |
| :--- | :---: | :---: | :--- |
| `encoder`（Embedding + N 层 Encoder） | 参与训练 | **保留并加载权重** | 端到端继续微调 |
| `pooler`（`<cls>` 的 Linear + Tanh） | 服务于 NSP | **保留并加载权重** | 端到端继续微调 |
| `mlm_head` | 服务于 MLM | **丢弃** | — |
| `nsp_head` | 服务于 NSP | **丢弃** | — |
| `classifier`（新接的下游任务头） | 不存在 | **新建** | 从零随机初始化，与主干一起训练 |

### 2. 四类常见下游任务怎么接“头”？

不管下游是什么 NLP 任务，主干 `BERTEncoder` 的结构**一行都不用改**，只是取 `encoded_x`（形状 $(B, L, d_{\text{model}})$）的方式不同：

1. **单句分类**（情感分析、垃圾邮件检测 —— 本样例实现）：
   输入 `[<cls>, 句子, <sep>]`，取 `pooler(encoded_x)` $\in \mathbb{R}^{B \times d_{\text{model}}}$，接 `Linear(d_model, num_classes)`。
2. **句对分类**（自然语言推理 NLI、语义相似度判断）：
   输入 `[<cls>, 句A, <sep>, 句B, <sep>]`（带 0/1 `segments`），同样取 `pooler(encoded_x)` 接 `Linear(d_model, num_classes)`。
3. **词元级标注**（命名实体识别 NER、词性标注）：
   不取 `<cls>`，直接对所有位置的 `encoded_x` $\in \mathbb{R}^{B \times L \times d_{\text{model}}}$ 接 `Linear(d_model, num_tags)`，得到 $(B, L, \text{num\_tags})$，逐词分类。
4. **抽取式问答**（如 SQuAD）：
   输入 `[<cls>, 问题, <sep>, 段落, <sep>]`，对段落中每个词元接 `Linear(d_model, 2)`，分别输出每个位置是“答案起点”和“答案终点”的得分。

### 3. 微调（Fine-tuning）vs 冻结特征提取（Feature Extraction）

- **冻结特征提取**：把 `encoder` 的参数设为 `requires_grad = False`，只训练最后新加的 `classifier`（相当于把 BERT 当作一个静态特征提取器）。
- **端到端微调（BERT 推荐做法）**：让梯度从 `classifier` 一路反传到 `BERTEncoder` 的每一层和嵌入层，**主干和分类头一起更新**。因为主干权重已经位于一个不错的语义空间，所以微调通常采用**更小的学习率**（真实大规模 BERT-Base 常见 $2\times 10^{-5} \sim 5\times 10^{-5}$，本微型玩具实验为 $8\times 10^{-4}$），避免步子太大把预训练学到的知识冲毁（灾难性遗忘）。

在 `pretrain_and_finetune.py` 中，我们专门打印了主干第 0 层注意力矩阵 `W_q` 在微调前后的差值 $L_2$ 范数，用来验证主干权重确实参与了端到端更新。

---

## 五、配套样例导读与实测结果解析

### 1. 样例设计逻辑

为了让“预训练到底帮了什么忙”肉眼可见，[pretrain_and_finetune.py](file:///d:/learning/learning/deeplearning/Attention_is_all_you_need/bert/pretrain_and_finetune.py) 设计了一个受控的**短影评场景**：

1. **阶段一（无标签预训练）**：提供 80 段语义连贯的影评段落（共 240 句，段内句式顺序打乱防止 NSP 走捷径，**全程不提供任何情感标签**）。模型仅通过 MLM 和 NSP，从语境共现中自己学出“好评词汇群”和“差评词汇群”的语义聚类。
2. **阶段二（极小标注集微调）**：
   - `FINETUNE_TRAIN` 只有 **8 条**带标签单句，且刻意只覆盖部分评价词（`great/good/fun/nice/happy/love` vs `bad/poor/boring/weak/hate`）；
   - `FINETUNE_TEST` 包含 **12 条**句式对称的未见测试句，里面的核心评价词（`wonderful/brilliant/warm/sweet/lovely/enjoy/recommend` vs `terrible/awful/dull/slow/noisy/messy/skip/dislike`）在微调训练集中**一次都没出现过**，只在阶段一的无标签语料中出现过。
3. **对照实验**：同样架构、同样超参数、同样 8 条微调训练集，对比“加载预训练主干微调”与“不加载预训练权重、直接从零训练”在 `FINETUNE_TEST` 上的泛化表现。

### 2. 实测输出与现象解读

运行命令：
```powershell
python Attention_is_all_you_need/bert/pretrain_and_finetune.py
```

实测关键日志如下（CPU 环境，词表大小 45，微型 BERT：$d_{\text{model}}=48, H=4, d_{\text{ffn}}=96, L=2$）：

```text
=== 阶段一：无标签预训练（180 epoch）===
  Pretrain Epoch   1/180 | total=4.3513 (mlm=3.6551, nsp=0.6963)
  Pretrain Epoch 100/180 | total=1.9525 (mlm=1.3066, nsp=0.6459)
  Pretrain Epoch 180/180 | total=1.8428 (mlm=1.2290, nsp=0.6137)

--- 预训练效果抽检 ---
  MLM 输入: the movie is <mask> and fun || we love this great film
      -> <mask> Top-3 预测: happy(0.19), great(0.16), good(0.15)
  MLM 输入: the story is <mask> and slow || we hate this bad film
      -> <mask> Top-3 预测: messy(0.20), noisy(0.15), slow(0.15)

=== 阶段二：下游情感分类（8 条训练集 -> 12 条未见词测试集）===
  1) 加载预训练主干微调 (Pretrain + Fine-tune):
     train_acc = 100.00% | test_acc = 100.00% (12/12)
     主干第 0 层 W_q 权重变化 L2 范数 = 0.4957

  2) 不加载预训练、从零训练 (From Scratch):
     train_acc = 100.00% | test_acc =  66.67% (8/12)
     主干第 0 层 W_q 权重变化 L2 范数 = 1.5940
```

这段实测结果非常值得细品，能直接印证三个理论知识点：

1. **无标签 MLM 真的学出了语义聚类**：在没有任何情感标签的情况下，给正面语境挖空（`the movie is <mask> and fun`），Top-3 预测全是正面形容词（`happy / great / good`）；给负面语境挖空（`the story is <mask> and slow`），Top-3 预测全是负面形容词（`messy / noisy / slow`）。
2. **预训练解决了“小标注集遇上未见词”的泛化难题**：从零训练在 8 条训练集上同样背到了 `100%` 准确率，但面对测试集里从未在训练集出现过的 `brilliant / warm / awful / dull / noisy / slow`，词向量停留在随机初始化附近，只能瞎蒙（测试集 `66.67%`）；而预训练后的 BERT 在阶段一就已经把这些词和 `great / bad` 映射进了相近的语义区域，微调只需少量样本做方向对齐（且主干权重只需温和微调，`W_q` 变化范数仅 `0.4957` 远小于从零训练的 `1.5940`），就在 12 条未见测试句上拿到 `100.00%`。
3. **关于 NSP 损失停留在 `~0.61` 的直观原因**：因为本玩具语料只有正/负两类语境，随机抽取负样本时有约 50% 的概率恰好抽到同情感的段落，且小步数下 MLM 梯度主导了表示学习；这也正好从侧面印证了业界后续（如 RoBERTa）认为“**MLM 是双向上下文表示的核心驱动力，NSP 贡献相对有限**”的经典观察。

---

## 六、常见疑问与进一步练习

1. **为什么 BERT 不能像 GPT 一样直接做开放式文本生成？**
   BERT 训练时没有因果掩码，依赖“已知左右两边，猜中间被挖空的词”，而不是“已知前面所有词，自回归地逐个生成下一个词”。要强行生成文本需要迭代采样或额外解码策略，效率与自然度远不如 Decoder-only（如 GPT）或 Encoder-Decoder（如 T5）。
2. **关于玩具语料的严谨边界说明**
   本样例词表仅几十个词、参数量仅数万、语料为构造的短影评段落，目的是让你在普通 CPU 上几秒内跑完并逐行观察张量形状、掩码机制、权重迁移与泛化原理。真实工业级 BERT-Base（12 层、$d_{\text{model}}=768$、12 头、FFN 3072、约 1.1 亿参数）需要使用 WordPiece 子词分词器，并在数 GB 级的维基百科与书籍语料上预训练。
3. **推荐动手尝试的小实验**
   - 在 `pretrain_and_finetune.py` 中尝试把 `encoder` 冻结（`for p in model.encoder.parameters(): p.requires_grad = False`），对比“冻结特征提取”与“端到端微调”的区别；
   - 在 `bert_model.py` 的 `MaskLMHead` 中把最后一层线性权重与 `encoder.embedding.token_embedding.weight` 做**权重共享（Weight Tying）**，计算一下总参数量减少了多少。
