# GPT 预训练与指令微调详解（从经典 GPT-2 到现代大模型）

> 本笔记配套同目录的代码与原理图文件：
> - [gpt_model.py](file:///d:/learning/learning/deeplearning/Attention_is_all_you_need/gpt/gpt_model.py)：经典 GPT-2 Decoder-only 主干、KV Cache 增量解码与手写 LoRA 注入/无损合并模块
> - [pretrain_and_sft.py](file:///d:/learning/learning/deeplearning/Attention_is_all_you_need/gpt/pretrain_and_sft.py)：串联“阶段一 CLM 自监督预训练 $\to$ 阶段二全量 SFT / LoRA SFT $\to$ KV Cache 与 LoRA 合并严格数值校验”的端到端脚本
> - 前置参考笔记：[BERT_预训练与微调详解.md](file:///d:/learning/learning/deeplearning/Attention_is_all_you_need/bert/BERT_预训练与微调详解.md)、[BERT_LoRA微调详解.md](file:///d:/learning/learning/deeplearning/Attention_is_all_you_need/bert/BERT_LoRA微调详解.md)

---

## 一、从 BERT 到 GPT：Decoder-only 架构的 4 处核心变化

学完原始 Transformer（Encoder-Decoder）和 BERT（Encoder-only）后，切入 **GPT（Generative Pre-trained Transformer，生成式预训练 Transformer）** 并不需要推倒重来。如果说 BERT 截取了 Transformer 的左半边（编码器），专门靠双向注意力做语义理解与分类；那么 GPT 截取的则是右半边（解码器），专门靠单向因果注意力做**自回归（Autoregressive）逐词生成**。

这里以现代大语言模型（Large Language Model, LLM）的共同基线 **经典 GPT-2** 为蓝本，对照已经熟悉的 BERT，主干结构其实只有 **4 处核心变化**（外加输入层去掉了 `SegmentEmbedding`）：

| 对比维度 | BERT（Encoder-only） | 经典 GPT-2（Decoder-only） | 为什么要这样改 |
| :--- | :--- | :--- | :--- |
| **1. 注意力模块结构** | 仅保留双向 Self-Attention（无 Cross-Attention） | 从标准 Transformer Decoder 中**去掉 Cross-Attention**，仅保留单向 Masked Self-Attention | Decoder-only 不再依赖独立的 Encoder 端输出，所有前缀指令与已生成文本拼在同一条序列里统一交互 |
| **2. 注意力掩码形式** | 仅屏蔽 `<pad>` 的 Padding 掩码（**双向全可见**） | **上三角因果掩码（Causal Mask）** + Padding 掩码，屏蔽所有 $j > i$ 的未来列 | 杜绝第 $i$ 个位置提前偷看 $i+1$ 及之后的词元，确保并行训练时的单步条件概率 $P(x_{i+1} \mid x_{\le i})$ 与推理时严格一致 |
| **3. 残差归一化位置** | **后置层归一化（Post-Layer Normalization, Post-LN）**：$\mathbf{y} = \text{LN}(\mathbf{x} + \text{SubLayer}(\mathbf{x}))$ | **前置层归一化（Pre-Layer Normalization, Pre-LN）**：$\mathbf{y} = \mathbf{x} + \text{SubLayer}(\text{LN}(\mathbf{x}))$，并在全部块末尾补一层 `ln_f` | Post-LN 的梯度每跨一层都要穿过 LayerNorm 雅可比矩阵，深层易发散；Pre-LN 留出一条无阻拦的恒等残差直通车，深层训练更稳健（现代 LLM 全部沿用 Pre-Norm） |
| **4. 输入输出权重共享** | `BERTForPreTraining` 的 `mlm_head` 在下游微调时直接丢弃 | **权重绑定（Weight Tying）**：`lm_head.weight` 与 `token_embedding.weight` 指向同一块内存（且 `lm_head` 无偏置） | 词表嵌入把 token ID 映射到语义空间，输出头把语义向量投影回词表打分，二者互为逆向对偶；共享权重既减少冗余参数，又能用词表输出梯度反向规范嵌入空间 |

补充两处代码实现里容易注意到的细节（对照 [gpt_model.py](file:///d:/learning/learning/deeplearning/Attention_is_all_you_need/gpt/gpt_model.py)）：

1. **没有 `SegmentEmbedding`**：BERT 需要 `segment_ids`（0/1）来区分句 A 和句 B，而 GPT 直接在词表里引入角色特殊词元（本样例为 `<user>` 与 `<assistant>`），靠序列位置和因果注意力自然感知角色边界；嵌入层也不再像 BERT 那样在相加后立刻做 `LayerNorm`，而是直接交给第 1 个 `GPTBlock` 的 `ln1`。
2. **Pre-LN 必须补 `ln_f`**：在 Pre-LN 架构里，每个块的输出是不断累加的残差和 $\mathbf{x}_0 + \sum_{\ell=1}^{N} \Delta \mathbf{x}_\ell$，它本身没有经过最终归一化，方差会随层数线性增长。因此在送入 `lm_head` 计算词表 logits 之前，必须经过最终层 `self.ln_f = nn.LayerNorm(d_model)` 收口。

---

## 二、全景架构图解与两阶段范式

下面这张全景图完整梳理了 GPT 从**阶段一因果语言模型预训练**、**无换头全权重迁移**、**阶段二指令微调（含 Prompt 屏蔽、Full SFT 与 LoRA SFT）**，到单层 `GPTBlock` 内部细节与 **KV Cache 增量加速** 的全链路，模块名与 [gpt_model.py](file:///d:/learning/learning/deeplearning/Attention_is_all_you_need/gpt/gpt_model.py) 一一对应：

![GPT 预训练与指令微调全景示意图](./gpt_pretrain_sft_arch.svg)

> 高清 2x 位图版本同目录已导出：[gpt_pretrain_sft_arch.png](./gpt_pretrain_sft_arch.png)（适合插入 PPT 或课程报告）。

### 1. 阶段一：自监督因果语言模型预训练（CLM Pre-training）

BERT 的预训练任务是完形填空（Masked Language Modeling, MLM）+ 下一句预测（Next Sentence Prediction, NSP）；而 GPT 的预训练任务极其简洁，只有一个：**因果语言模型（Causal Language Modeling, CLM）**，也就是给定前缀预测下一个词元（Next-Token Prediction）。

#### 错位切片构造输入与标签
对于一条无标注文本 $[w_1, w_2, \dots, w_n]$，先拼接起止符并用 `<pad>` 补齐到 `max_seq_len`：

$$\text{seq} = [\text{<bos>}, w_1, w_2, \dots, w_n, \text{<eos>}, \text{<pad>}, \dots]$$

然后沿时间步错开 1 位切片（对应 `CLMPretrainDataset`）：
- **模型输入**：$\mathbf{x} = \text{seq}[:-1]$，形状 $(B, L-1)$；
- **监督目标**：$\mathbf{y} = \text{seq}[1:]$，形状 $(B, L-1)$，并把其中所有 `<pad>` 替换成 `-100`。

在单次前向传播中，得益于 `CausalSelfAttention` 里的上三角掩码矩阵，位置 $t$ 的隐状态 $\mathbf{h}_t$ 严格只聚合了 $\mathbf{x}_{\le t}$ 的信息，经 `ln_f` 与 `lm_head` 输出词表打分 $\hat{\mathbf{Y}} \in \mathbb{R}^{B \times (L-1) \times V}$。所有非 `<pad>` 位置可以**一次并行计算**标准自回归交叉熵损失：

$$\mathcal{L}_{\text{CLM}} = -\frac{1}{|\mathcal{M}|} \sum_{(b, t) \in \mathcal{M}} \log P_\theta\!\left(y_{b, t} \mid x_{b, \le t}\right) = -\frac{1}{|\mathcal{M}|} \sum_{(b, t) \in \mathcal{M}} \log \frac{\exp\!\left(\hat{y}_{b, t, y_{b, t}}\right)}{\sum_{v=1}^{V} \exp\!\left(\hat{y}_{b, t, v}\right)}$$

其中 $\mathcal{M} = \{(b, t) \mid y_{b, t} \neq -100\}$ 是当前批次中全部有效预测位置的集合。衡量语言模型拟合程度的常用指标是**困惑度（Perplexity, PPL）**：

$$\text{PPL} = \exp\!\left(\mathcal{L}_{\text{CLM}}\right)$$

直观上，$\text{PPL}$ 可以理解为“模型在每一步预测下一个词时，平均在多少个等概率候选词之间犹豫”。词表大小为 $V=61$ 时，随机猜测的 $\text{PPL} \approx 61$；若降到 $1.98$，说明模型在绝大多数语境下已经能高度确定后续词元。

> [!TIP]
> **与 BERT MLM 的样本效率对比**：BERT 每条序列只抽取约 15% 的位置计算 MLM 损失；而 GPT 的 CLM 借助上三角因果掩码，让序列里 **100% 的有效词元**都在一次前向传播中产生监督信号，每条语料的梯度利用率明显更高。

---

### 2. 阶段二：有监督指令微调（Instruction SFT）

只做完 CLM 预训练的基座模型（Base Model）本质上是一个“高智商文本续写机”。你给它输入一句影评并问它情感极性，它往往会顺着语境继续编下一句影评，或者吐出一个句号草草收尾，并不知道你希望它按固定格式回答问题。

把“续写机”改造成听懂人话的“对话助手”，第一步就是**有监督指令微调（Supervised Fine-Tuning, SFT）**。理解 SFT 要吃透下面两个最容易被初学者忽略的核心设计：

#### （1）为什么 GPT 微调不需要像 BERT 那样换掉输出头 `lm_head`？
回忆 [BERT_预训练与微调详解.md](file:///d:/learning/learning/deeplearning/Attention_is_all_you_need/bert/BERT_预训练与微调详解.md)：BERT 预训练完之后，调用 `save_backbone()` 只保存 `encoder` 和 `pooler`，**直接扔掉 `mlm_head` 和 `nsp_head`**，下游做情感分类时必须新接一个随机初始化的 `Linear(d_model, 2)` 分类头。

GPT 完全不同：它把情感分类、翻译、问答、摘要等一切下游任务，都统一写成**“给定对话前缀，在同一个词表上继续预测下一个词元”**。因此：
- 预训练和 SFT 使用的是**一模一样的 `GPTModel` 类**；
- `save_checkpoint()` / `load_checkpoint()` **完整保存并加载包含 `lm_head` 在内的 100% 权重**，并且保持 `lm_head.weight is token_embedding.weight` 的权重绑定关系；
- 哪怕切到 **低秩适配（Low-Rank Adaptation, LoRA）** 微调模式，也不像 BERT LoRA 那样需要单独留一个可训练的 `classifier`，GPT 可以把整套基座（含嵌入层、全部 `GPTBlock`、`ln_f` 和 `lm_head`）全部冻结，**只训练挂在 `W_q` 与 `W_v` 旁边的低秩矩阵 $A, B$**。

#### （2）为什么 Prompt 部分的标签必须填 `-100` 屏蔽损失？
在 `SFTDataset` 中，一条 `(prompt, answer)` 指令样本先拼成完整序列（`build_sft_sequence`）：

$$\text{seq} = [\text{<bos>}, \text{<user>}, p_1, \dots, p_m, \text{<assistant>}, a_1, \dots, a_k, \text{<eos>}, \text{<pad>}, \dots]$$

构造未错位标签 `labels_full` 时，代码把从索引 `0` 一直到 `<assistant>`（记其索引为 `assistant_pos`）以及末尾所有 `<pad>` 全部设为 `-100`，仅保留 $a_1, \dots, a_k, \text{<eos>}$ 的真实词元 ID；随后同样执行错位切片 `x = seq[:-1]`, `y = labels_full[1:]`。对齐后的每一对 `(x[t], y[t])` 如下：

| 位置索引 $t$ | 输入词元 `x[t]` | 目标词元 `y[t]` | 是否参与前向注意力 | 是否计入 Loss 与反传梯度 |
| :---: | :---: | :---: | :---: | :---: |
| $0$ | `<bos>` | `-100`（屏蔽 `<user>`） | 是 | 否 |
| $1$ | `<user>` | `-100`（屏蔽 $p_1$） | 是 | 否 |
| $2 \dots m+1$ | $p_1 \dots p_m$ | `-100`（屏蔽 $p_2 \dots \text{<assistant>}$） | 是 | 否 |
| $m+2$ (`assistant_pos`) | **`<assistant>`** | **`a_1`** | 是 | **是** |
| $m+3 \dots m+k+1$ | $a_1 \dots a_{k-1}$ | $a_2 \dots a_k$ | 是 | **是** |
| $m+k+2$ | $a_k$ | **`<eos>`** | 是 | **是** |

注意这里非常关键的**前向与反向不对称**：
- **前向传播时，Prompt 词元完整参与注意力计算**：模型必须读懂 `<user> ...` 里的整段影评，才能在 `<assistant>` 位置汇聚出正确语义；
- **反向传播时，`nn.CrossEntropyLoss(ignore_index=-100)` 让 Prompt 位置梯度严格为 0**，损失只统计助手回答和终止符 `<eos>`：
  $$\mathcal{L}_{\text{SFT}} = -\frac{1}{k+1} \sum_{t = \text{assistant\_pos}}^{\text{assistant\_pos} + k} \log P_\theta\!\left(y_t \mid x_{\le t}\right)$$

如果不屏蔽 Prompt 损失，会带来三个实际问题：
1. **浪费容量背诵用户提问**：真实对话里 Prompt 往往远长于 Answer（例如贴一段 2000 字文档只问一个简短结论），如果对 Prompt 算损失，大部分梯度都在逼模型学习“预测用户会怎么提问”，而不是“作为助手该如何作答”；
2. **梯度稀释**：Answer 区域的梯度被大量 Prompt token 的交叉熵平均稀释，格式对齐收敛慢且不稳定；
3. **破坏任务边界**：SFT 的目标是激发预训练阶段已学好的语言知识、学会在 `<assistant>` 后输出规范答案并在合适位置吐出 `<eos>` 停下来，而不是重新背一遍输入模板。

---

## 三、自回归生成与 KV Cache 增量加速

训练时整条序列已知，可以并行一次算完；但推理生成阶段（`GPTModel.generate`），模型必须逐个词元自回归地生成：每算出一个新词，就拼到序列末尾作为下一步的输入，直到生成 `<eos>` 或达到 `max_new_tokens`。

如果不加任何优化，每次生成第 $t$ 个词都把迄今为止的全部 $t$ 个词重新喂进模型，就会存在海量重复计算。工业界推理引擎的标准解法是 **键值缓存（Key-Value Cache, KV Cache）**。

### 1. 为什么历史位置的 $K$ 和 $V$ 严格不变？
用数学归纳法看一遍就彻底清楚了。设第 $\ell$ 层在位置 $t$ 的隐状态为 $\mathbf{h}_t^{(\ell)}$：
- 第 $0$ 层（嵌入层）：$\mathbf{h}_t^{(0)} = \text{TokenEmb}(x_t) + \text{PosEmb}(t)$，只取决于当前词元 $x_t$ 和绝对位置 $t$；
- 归纳步：假设第 $\ell-1$ 层所有历史隐状态 $\mathbf{h}_0^{(\ell-1)}, \dots, \mathbf{h}_t^{(\ell-1)}$ 不受未来词元影响。进入第 $\ell$ 层 `GPTBlock` 时，`CausalSelfAttention` 的上三角掩码严格阻断了 $j > t$ 的列，所以位置 $t$ 的注意力输出和随后的逐位置 FFN 都只依赖 $\le t$ 的隐状态。

由此得出结论：**一旦历史词元 $x_0, \dots, x_{L_{\text{past}}-1}$ 已经通过前向传播，往序列末尾追加新词元 $x_{L_{\text{past}}}$ 时，所有层在所有历史位置 $t < L_{\text{past}}$ 上的隐状态 $\mathbf{h}_t^{(\ell)}$ 以及由它们投影出的键向量 $\mathbf{k}_t^{(\ell)}$、值向量 $\mathbf{v}_t^{(\ell)}$ 在数学上严格不变！** 把它们缓存在显存里，后续每一步直接复用即可。

### 2. Prefill 与 Decode 两阶段张量流转

对照 [gpt_model.py](file:///d:/learning/learning/deeplearning/Attention_is_all_you_need/gpt/gpt_model.py) 中的 `CausalSelfAttention.forward` 与 `GPTModel.generate`，带 KV Cache 的推理被清晰拆为两个阶段：

1. **阶段 1：Prefill（首轮预填充，只执行 1 次）**
   - 一次性送入完整用户提示词 `input_ids`，形状 $(B, L_p)$；
   - 各层并行投影出 $\mathbf{Q}, \mathbf{K}, \mathbf{V} \in \mathbb{R}^{B \times H \times L_p \times d_h}$，施加因果掩码切片 `causal_mask[0:L_p, :L_p]` 完成多头注意力；
   - 把每层的 $(\mathbf{K}, \mathbf{V})$ 存入 `past_kvs`，每层缓存形状为 $(B, H, L_p, d_h)$；
   - 取最后一个时间步的 `logits[:, -1, :]` 选出第一个新词元 $t_{\text{new}}$（形状 $(B, 1)$）。

2. **阶段 2：Decode（逐词增量解码，循环执行直至 `<eos>`）**
   - 每步只送入上一步刚生成的 **1 个新词元** `next_input`，形状 $(B, 1)$；
   - **位置编码必须加偏移**：`past_len = past_kvs[0][0].size(2)`，新词元的绝对位置索引必须构造为 `positions = [past_len]`，否则新词元会误用位置 0 的位置嵌入；
   - 当前步只对这 1 个新词元做投影，得到 $\mathbf{q}_{\text{new}}, \mathbf{k}_{\text{new}}, \mathbf{v}_{\text{new}} \in \mathbb{R}^{B \times H \times 1 \times d_h}$；
   - 沿序列维 `dim=2` 把新算出的 $\mathbf{k}_{\text{new}}, \mathbf{v}_{\text{new}}$ 拼到历史缓存末尾：
     $$(B, H, L_{\text{past}}, d_h) \xrightarrow{\text{torch.cat}(\dots,\,\text{dim}=2)} (B, H, L_{\text{past}} + 1, d_h)$$
   - 注意力分数变为单行向量乘矩阵：
     $$(B, H, 1, d_h) \times (B, H, d_h, L_{\text{past}} + 1) \longrightarrow (B, H, 1, L_{\text{past}} + 1)$$
     此时 $L_q = 1$，新词元本身就位于最右侧位置 $L_{\text{past}}$，所有 $0 \dots L_{\text{past}}$ 列都是合法历史或自身，不需要额外上三角掩码（见 `gpt_model.py` 第 199 行 `if L_q > 1:`）。

### 3. 计算复杂度收益与显存墙代价

以序列当前总长度为 $L$、隐藏维为 $d$ 估算注意力与投影的计算量：

| 推理模式 | 单步序列输入长度 | 单步注意力矩阵规模 | 生成 $L$ 个词的总计算量 | 核心瓶颈 |
| :--- | :---: | :---: | :---: | :--- |
| 无 KV Cache（`use_cache=False`） | $L$ | $O(L^2)$ | $O(L^3)$ | 重复重算全部历史投影与注意力 |
| **启用 KV Cache（`use_cache=True`）** | **$1$** | **$O(L)$** | **$O(L^2)$** | **显存容量与显存带宽（Memory-bound）** |

KV Cache 是典型的**空间换时间**：每生成一个词元，都要在显存中为全部 $N_{\text{layers}}$ 层保存历史 $\mathbf{K}$ 和 $\mathbf{V}$。单份 KV Cache 占用的字节数为：

$$\text{Memory}_{\text{KV}} = 2 \cdot N_{\text{layers}} \cdot B \cdot L \cdot H_{\text{kv}} \cdot d_h \cdot \text{bytes\_per\_elem}$$

在长上下文（如 $L = 128\text{K}$）与大并发批次 $B$ 下，KV Cache 体积很容易超过模型权重本身，且 Decode 每步只做 1 个 token 的矩阵-向量乘却要从显存（HBM）完整搬运整套权重与全部历史 KV，形成著名的“显存带宽墙”。这正是第五节现代大模型引入 GQA、MLA 与混合线性注意力的直接动因。

---

## 四、配套代码导读与实测结果解析

### 1. 代码模块映射与参数核算

两个配套文件按“模型定义”与“训练评估脚本”解耦，便于逐行对照张量形状：

- [gpt_model.py](file:///d:/learning/learning/deeplearning/Attention_is_all_you_need/gpt/gpt_model.py) 核心组件：
  - **词表与序列工具**：`GPTVocab`（固定 6 个特殊词元 `0..5`：`<pad>`, `<unk>`, `<bos>`, `<eos>`, `<user>`, `<assistant>`）、`build_sft_prompt`、`build_sft_sequence`；
  - **Decoder-only 主干**：`CausalSelfAttention`（上三角 `register_buffer` 掩码 + `past_kv` 拼接）、`PositionWiseFFN`（`Linear -> GELU -> Linear`）、`GPTBlock`（Pre-LN 双子层）、`init_gpt_weights`（GPT-2 风格 $\mathcal{N}(0, 0.02)$ 初始化）、`GPTModel`（含 `ln_f`、Weight Tying `lm_head`、`generate` 与完整 `save_checkpoint` / `load_checkpoint`）；
  - **手写 LoRA 工具**：`LoRALinear`（含无损合并 `merge_to_linear`）、`inject_lora_to_gpt`、`merge_lora_in_gpt`、`count_parameters`（自动对 Weight Tying 共享权重去重）。
- [pretrain_and_sft.py](file:///d:/learning/learning/deeplearning/Attention_is_all_you_need/gpt/pretrain_and_sft.py) 核心流程：
  - `build_unlabeled_passages` 构造 200 条无标签影评段落；
  - `CLMPretrainDataset` 与 `SFTDataset` 分别实现错位自回归与 Prompt Loss Masking；
  - `run_clm_pretraining` 与 `run_instruction_sft`（支持 `"full"` 与 `"lora"`）；
  - `generate_continuation`、`evaluate_sft`（严格精确匹配 Exact Match）；
  - `verify_kv_cache_equivalence` 与 `verify_lora_merge_equivalence` 两个 `assert` 级数值校验函数。

本实验采用微型经典 GPT-2 配置：$V = 61$，$d_{\text{model}} = 64$，$H = 4$（$d_h = 16$），$d_{\text{ffn}} = 256 = 4 d_{\text{model}}$，$N_{\text{layers}} = 2$，`max_len = 64`，`dropout = 0.1`。逐项核算参数量：
- `token_embedding`（与 `lm_head` 共享）：$61 \times 64 = 3,904$（启用 Weight Tying 省去重复的 `3,904`；若是真实 GPT-2 124M，$V=50257, d=768$，可省约 3,860 万参数）；
- `pos_embedding`：$64 \times 64 = 4,096$；
- 2 层 `GPTBlock`：每层含 `ln1`/`ln2`（$2 \times 128$）、4 个注意力线性层（$4 \times 4,160 = 16,640$）与 FFN（$16,640 + 16,448 = 33,088$），每层 `49,984`，两层共 `99,968`；
- `ln_f`：`128`。
- **原始基座总计**：$3,904 + 4,096 + 99,968 + 128 = \mathbf{108,096}$。
- **注入 LoRA 后**（$r = 4, \alpha = 8.0, \text{dropout} = 0.05$，注入 2 层 `GPTBlock` 的 `W_q` 与 `W_v` 共 4 个 $64 \times 64$ 矩阵）：每个投影矩阵新增 $A(4 \times 64) + B(64 \times 4) = 512$ 参数（即每层 `GPTBlock` 新增 `1,024`），4 个矩阵共新增 **`2,048`** 个可训练参数，总参数变为 **`110,144`**，可训练占比仅 **`1.86%`**。

### 2. 实验设计与实测结果

为了清晰隔离“预训练学语义”与“SFT 学指令格式”，实验刻意设计了与 BERT 笔记一脉相承的**未见评价词泛化测试**：
- **阶段一无标签预训练**（200 条自然影评，65 epochs，`batch_size=32`，`lr=3e-3`）：完全不含 `<user>`/`<assistant>` 或问答标签，但正面词群与负面词群各自在自然影评语境中共现；
- **阶段二 SFT 训练集**（仅 16 条）：只包含基础评价词（`great/good/fun/nice/happy/love` 与 `bad/poor/boring/weak/tired/hate`）；
- **阶段二 SFT 测试集**（12 条，正负各 6 条）：所有核心评价词（`wonderful/brilliant/warm/sweet/lovely/enjoy/praise` 与 `terrible/awful/dull/slow/noisy/messy/dislike/regret`）在 SFT 训练集里**从未出现过**，仅在阶段一无标签语料中出现过。评估采用最严格的**精确匹配（Exact Match, EM）**，要求模型从 `<assistant>` 开始贪心生成直到 `<eos>`，与参考答案逐词完全一致才算通过。

运行命令（普通 CPU 环境十几秒内即可完整复现）：
```powershell
python Attention_is_all_you_need/gpt/pretrain_and_sft.py
```

#### （1）阶段一 CLM 预训练收敛与自由续写抽检
- 损失与困惑度平滑收敛：`clm_loss` 从 **`3.6157` 降至 `0.6829`**，困惑度 `PPL` 从 **`37.18` 降至 `1.98`**。
- 自由续写抽检（无任何指令格式）：
  - 输入前缀 `the movie is wonderful and` $\to$ 续写：`brilliant . everyone enjoy this sweet acting .`
  - 输入前缀 `the story feels terrible and` $\to$ 续写：`dull . this review shows negative sentiment , we skip`

可以看到，哪怕从未给过情感标签，单靠 Next-Token Prediction，模型已经把正面/负面语境的语义连贯性与词汇聚类学出来了。

#### （2）阶段二三方同起点实测对比（同一份 `gpt_pretrained.pt`）

| 模型 / 微调方式 | 训练配置 | 可训参数 / 总参数（占比） | 第 0 层 `W_q` 原权重变化 $L_2$ | SFT 训练集 EM | 未见词测试集 EM（12 条） |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Pretrained Base（无 SFT）** | 直接评估预训练基座 | `0 / 108,096` (`0.00%`) | `0.0000` | `0.00%` | **`0.00%`** |
| **Full SFT（全量微调）** | 45 epochs, `lr=1.5e-3` | `108,096 / 108,096` (`100.00%`) | `1.1737` | `100.00%` | **`100.00%`** |
| **LoRA SFT（`W_q`, `W_v`, `r=4`）** | 80 epochs, `lr=5e-3` | `2,048 / 110,144` (`1.86%`) | **`0.0000`** | `100.00%` | **`100.00%`** |

抽取未见评价词测试集中的典型生成样例（正负对照）：

| 测试指令（Prompt） | Pretrained Base 输出 | Full SFT & LoRA SFT 输出（参考答案） |
| :--- | :--- | :--- |
| `<user> review : the film is wonderful and lovely . sentiment ? <assistant>` | `.` | `sentiment is positive , verdict is recommend` |
| `<user> review : the story is brilliant and warm . sentiment ? <assistant>` | `is positive .` | `sentiment is positive , verdict is recommend` |
| `<user> review : the film is terrible and messy . sentiment ? <assistant>` | `is positive .` | `sentiment is negative , verdict is skip` |

这组对比直接印证了三个核心结论：
1. **预训练给“知识”，SFT 给“对齐”**：Pretrained Base 其实已经知道 `wonderful` 是好词、`terrible` 是差词（自由续写能证明），但它从未见过 `<user> ... <assistant>` 对话格式，只能按自然文本惯性吐出 `.` 或 `is positive .`，导致测试集精确匹配为 `0.00%`；仅需 16 条带 Prompt 屏蔽的 SFT 样本，就激活了规范回答格式并泛化到全部 12 条未见评价词。
2. **LoRA SFT 以 1.86% 参数追平全量微调**：锁死 100% 原始权重（`W_q` 原权重变化严格为 `0.0000`），仅训练 `W_q` 与 `W_v` 的低秩旁路，同样在 12 条未见测试集上达到 `100.00%`。同时注意工程细节：因为 LoRA 仅更新少量低秩参数且 $B$ 零初始化，实践中通常需要比全量微调稍大的学习率（这里为 `5e-3` vs `1.5e-3`）和更多步数（80 vs 45 epochs）来充分收敛。
3. **两项严格数值断言全部通过**：
   - **KV Cache 数值等价性校验**（4 条测试指令，`use_cache=True` vs `use_cache=False`）：多步贪心生成的 token ID **100% 完全一致**，每一步词表 logits 最大绝对误差仅 **`2.86e-06`**（远小于阈值 `1e-5`，属于 float32 矩阵乘累加顺序差异造成的浮点舍入）；
   - **LoRA 无损合并校验**（`merge_lora_in_gpt`）：合并后总参数量严格从 **`110,144` 还原为 `108,096`**（推理零额外显存与延迟），合并前后 logits 最大绝对误差仅 **`3.04e-06`**（`< 1e-5`），合并后的测试集准确率保持 **`100.00%`**。

> [!NOTE]
> **关于玩具语料的严谨边界说明**
> 本脚本词表仅 61 个空格分词词元、语料为 200 条受控影评段落、模型仅约 10.8 万参数，目的是让你在普通 CPU 上十几秒内完整跑通并验证每处公式、掩码、缓存和数值断言。真实工业级 LLM 至少有四层额外复杂度：(1) 使用字节级 BPE（Byte-Pair Encoding）等子词分词器处理数万到十几万词表；(2) 在数万亿 token 互联网语料上通过分布式数据/张量/流水线并行预训练；(3) SFT 往往采用多样本拼接（Sequence Packing）与多轮对话掩码；(4) SFT 之后还会衔接基于人类反馈的强化学习（Reinforcement Learning from Human Feedback, RLHF）、直接偏好优化（Direct Preference Optimization, DPO）或组相对策略优化（Group Relative Policy Optimization, GRPO）等后训练阶段，进一步对齐安全性与复杂推理能力。

---

## 五、从经典 GPT-2 到现代大模型（LLaMA / Qwen3 / Qwen3.5 / DeepSeek）的五大架构优化

虽然 LLaMA-3、Qwen3、Qwen3.5 和 DeepSeek-V3 依然坚守 **Decoder-only + Pre-Norm + 自回归 CLM** 这条主线，但为了把模型从 GPT-2 的亿级参数推到百亿/千亿规模、上下文从 `1024` 推到 `128K ~ 1M`，工业界对经典 GPT-2 的核心子模块做了 **五项系统性升级**。

下面这张全景图逐模块拆解了这五项演进的数学原理、计算收益与代表模型配置：

![经典 GPT-2 到现代大模型架构演进全景图](./gpt_to_modern_llm_upgrades.svg)

> 高清 2x 位图版本同目录已导出：[gpt_to_modern_llm_upgrades.png](./gpt_to_modern_llm_upgrades.png)。

### 1. 归一化升级：LayerNorm $\to$ RMSNorm

经典 GPT-2 使用标准 `LayerNorm`，先沿最后一维求均值 $\mu$ 与方差 $\sigma^2$，做去中心化与缩放后再加上偏置 $\boldsymbol{\beta}$：

$$\text{LayerNorm}(\mathbf{x}) = \frac{\mathbf{x} - \mu}{\sqrt{\sigma^2 + \varepsilon}} \odot \boldsymbol{\gamma} + \boldsymbol{\beta}$$

现代 LLM 几乎全面改用 **均方根归一化（Root Mean Square Normalization, RMSNorm）**：

$$\text{RMS}(\mathbf{x}) = \sqrt{\frac{1}{d}\sum_{i=1}^{d} x_i^2 + \varepsilon}, \qquad \text{RMSNorm}(\mathbf{x}) = \frac{\mathbf{x}}{\text{RMS}(\mathbf{x})} \odot \boldsymbol{\gamma}$$

- **为什么可行？** 消融实验表明，LayerNorm 真正稳定训练的核心机制是“缩放不变性（Re-scaling）”，而不是“平移不变性（Re-centering）”。
- **工程收益**：省去了求均值 $\mu$ 的规约操作和偏置参数 $\boldsymbol{\beta}$，在 GPU 融合算子（Fused Kernel）中减少一次显存读写，归一化算子耗时可降低 **10% ~ 20%**，而语言建模效果几乎无损。
- **前沿细节（QK-Norm）**：像 Qwen3 等模型还会在注意力点积前对 $\mathbf{Q}$ 和 $\mathbf{K}$ 各自施加 RMSNorm（即 QK-Norm），防止深层训练时注意力 logits 幅值失控爆炸。

### 2. 位置编码升级：可学习绝对位置嵌入 $\to$ 旋转位置编码（RoPE）

经典 GPT-2 给每个绝对位置 $0, 1, \dots, \text{max\_len}-1$ 分配一张查表向量 `pos_embedding`。这有两个硬伤：超出 `max_len` 直接越界报错（无法外推），且位置信息在输入层相加后容易在深层衰减。

现代 LLM 普遍采用 **旋转位置编码（Rotary Position Embedding, RoPE）**：不再把位置加到输入 $\mathbf{x}$ 上，而是在每一层计算注意力之前，直接把 $\mathbf{q}, \mathbf{k} \in \mathbb{R}^{d_h}$ 按相邻两维分成 $d_h/2$ 组二维向量，对位于位置 $m$ 的第 $i$ 组 $(q_{2i}, q_{2i+1})$ 施加角度为 $m\theta_i$ 的二维旋转（频率 $\theta_i = \text{base}^{-2i/d_h}$）：

$$\begin{pmatrix} q_{2i}^{(m)} \\ q_{2i+1}^{(m)} \end{pmatrix} = \begin{pmatrix} \cos(m\theta_i) & -\sin(m\theta_i) \\ \sin(m\theta_i) & \cos(m\theta_i) \end{pmatrix} \begin{pmatrix} q_{2i} \\ q_{2i+1} \end{pmatrix}$$

RoPE 最精妙的数学性质来自旋转矩阵的正交性 $\mathbf{R}_m^\top \mathbf{R}_n = \mathbf{R}_{n-m}$：

$$\left(\mathbf{R}_m \mathbf{q}\right)^\top \left(\mathbf{R}_n \mathbf{k}\right) = \mathbf{q}^\top \mathbf{R}_m^\top \mathbf{R}_n \mathbf{k} = \mathbf{q}^\top \mathbf{R}_{n-m} \mathbf{k}$$

- **绝对操作、相对结果**：虽然给每个位置乘的是只依赖自身绝对下标的矩阵 $\mathbf{R}_m$，但注意力点积的结果**严格只取决于相对距离 $(m - n)$**，与绝对起点无关；
- **模长守恒与远程衰减**：旋转不改变向量模长（$\|\mathbf{R}_m \mathbf{q}\| = \|\mathbf{q}\|$），同时不同频率分量叠加会在相对距离增大时带来自然的期望衰减；
- **长上下文外推**：没有固定查表上限，配合调大底数 $\text{base}$（例如从 `10,000` 扩到 `500,000` 或 `1,000,000`，即 ABF）以及 NTK / YaRN 频段缩放，可以把上下文窗口稳定拓展到 128K 乃至 1M。

### 3. 前馈网络升级：GELU 两层 FFN $\to$ SwiGLU 三矩阵门控 FFN

经典 GPT-2 的 `PositionWiseFFN` 只有两个线性矩阵，先把维度升到 $4d$，过 `GELU` 再降回 $d$（无偏置时参数量 $2 \cdot d \cdot 4d = 8d^2$）。现代 LLM 改用 **SwiGLU（Swish-Gated Linear Unit）** 三矩阵门控结构（通常省去偏置）：

$$\text{SwiGLU}(\mathbf{x}) = \Big(\text{SiLU}\!\left(\mathbf{x}\mathbf{W}_{\text{gate}}\right) \odot \left(\mathbf{x}\mathbf{W}_{\text{up}}\right)\Big)\mathbf{W}_{\text{down}}, \qquad \text{SiLU}(z) = z \cdot \sigma(z)$$

- **为什么隐藏维从 $4d$ 缩成 $\frac{8}{3}d$？** SwiGLU 用了 3 个投影矩阵（$\mathbf{W}_{\text{gate}}, \mathbf{W}_{\text{up}} \in \mathbb{R}^{d \times d_{\text{ff}}}$ 和 $\mathbf{W}_{\text{down}} \in \mathbb{R}^{d_{\text{ff}} \times d}$），总参数量为 $3 d \cdot d_{\text{ff}}$。为了与经典 $4d$ FFN（$8d^2$ 参数）保持参数量与计算量持平，令 $3 d \cdot d_{\text{ff}} = 8d^2$，即得：
  $$d_{\text{ff}} = \frac{8}{3} d \approx 2.67 d$$
  工程实现中通常再向上取整到 128 或 256 的整数倍，以对齐 GPU Tensor Core 访存宽度。
- **核心收益**：$\text{SiLU}(\mathbf{x}\mathbf{W}_{\text{gate}})$ 充当逐通道软门控，动态决定放行或抑制 $\mathbf{x}\mathbf{W}_{\text{up}}$ 的哪些特征通道；在相同 FLOPs 下，SwiGLU 的困惑度稳定低于 ReLU/GELU 两层 FFN。

### 4. 注意力与 KV Cache 压缩：MHA $\to$ GQA $\to$ MLA

为了攻克第三节提到的 Decode 阶段 KV Cache 显存墙，注意力机制演化出了三条递进路线：

| 注意力方案 | 每 token 每层 KV Cache 缓存量 | 相对 MHA 压缩比 | 核心机制与代表模型 |
| :--- | :---: | :---: | :--- |
| **多头注意力（Multi-Head Attention, MHA）** | $2 H_q d_h$ | $1\times$（基线） | 每个 Query 头独占 1 组 K/V（$H_{kv} = H_q$）；表达力最强但显存开销最大（GPT-2 / GPT-3 / LLaMA-1） |
| **分组查询注意力（Grouped-Query Attention, GQA）** | $2 H_{kv} d_h$（$H_{kv} \ll H_q$） | 降 **$4\times \sim 8\times$** | 将 $H_q$ 个 Query 头分成 $H_{kv}$ 组，组内共享同一份 K/V（例如 LLaMA-3 70B 用 64 个 Q 头共享 8 组 KV 头，KV Cache 直降 8 倍）；当 $H_{kv}=1$ 时退化为**多查询注意力（Multi-Query Attention, MQA）**；精度几乎持平 MHA，吞吐逼近 MQA（LLaMA-3 / Qwen2.5 / Qwen3） |
| **多头潜在注意力（Multi-head Latent Attention, MLA）** | $d_c + d_R$ | 降 **90%+（~15$\times$）** | DeepSeek-V2 / V3 / R1 原创：把隐状态 $\mathbf{h}_t$ 低秩投影成一个极短的联合 KV 潜在向量 $\mathbf{c}_t^{KV} \in \mathbb{R}^{d_c}$（如 $d_c=512$），推理时**只缓存 $\mathbf{c}_t^{KV}$**，不再缓存展开后的多头 K/V |

MLA 还有两处堪称教科书级别的线性代数技巧：
1. **矩阵吸收（Matrix Absorption）**：虽然理论上需要通过升维矩阵还原 $\mathbf{k}_t^C = \mathbf{W}^{UK}\mathbf{c}_t^{KV}$ 和 $\mathbf{v}_t^C = \mathbf{W}^{UV}\mathbf{c}_t^{KV}$，但计算注意力打分 $\mathbf{q}_t^\top \mathbf{k}_j^C = (\mathbf{W}_Q \mathbf{h}_t)^\top (\mathbf{W}^{UK} \mathbf{c}_j^{KV}) = \mathbf{h}_t^\top (\mathbf{W}_Q^\top \mathbf{W}^{UK}) \mathbf{c}_j^{KV}$ 时，可以把 $\mathbf{W}^{UK}$ 提前吸收进 $\mathbf{W}_Q$（同理 $\mathbf{W}^{UV}$ 吸收进 $\mathbf{W}_O$），推理时完全不必显式展开高维 K/V！
2. **解耦 RoPE（Decoupled RoPE）**：如果直接把位置相关的旋转矩阵 $\mathbf{R}_m, \mathbf{R}_n$ 夹在 $\mathbf{W}_Q$ 和 $\mathbf{W}^{UK}$ 中间，矩阵乘法结合律会被打断、无法吸收。因此 MLA 专门分出一条很窄的共享位置支路 $\mathbf{k}_t^R \in \mathbb{R}^{d_R}$（如 $d_R = 64$）单独承载 RoPE，与 $\mathbf{c}_t^{KV}$ 拼接后总缓存仅 $d_c + d_R$，兼顾位置编码与极致压缩。

### 5. 稀疏混合专家（MoE）与混合线性注意力延伸

在稠密（Dense）模型里，每增加一倍 FFN 参数，每个 token 的推理计算量（FLOPs）就会同比翻倍。**混合专家模型（Mixture of Experts, MoE）** 把单层单一的大 FFN 拆成 $N$ 个独立的专家网络 $E_1, \dots, E_N$，由轻量门控路由器（Router）根据当前 token 的隐状态动态挑出得分最高的 $K$ 个专家（$K \ll N$）加权计算：

$$\mathbf{s} = \mathbf{x}_t \mathbf{W}_r, \qquad \mathbf{g} = \text{Softmax}\!\left(\text{Top-}K(\mathbf{s})\right), \qquad \mathbf{y}_t = \sum_{i \in \text{Top-}K} g_i \, E_i(\mathbf{x}_t)$$

- **核心价值（解耦容量与算力）**：模型可以拥有几百亿到数千亿总参数来存储海量知识，但每个 token 推理时只激活其中极小一部分，从而同时获得大模型的知识容量与小模型的推理速度。训练时通常配合负载均衡辅助损失（Auxiliary Loss）或无辅助损失偏置路由策略，防止所有 token 扎堆涌向少数几个专家（路由坍缩）。
- **代表性稀疏激活比例**：
  - **Qwen3-30B-A3B**：总参数 30.5B，128 个专家每次激活 Top-8，仅激活 **3.3B**（约 10.8%）；
  - **Qwen3.5-35B-A3B**：总参数 35B，仅激活 **3B**（约 8.6%），端侧/单卡即可获得高吞吐；
  - **DeepSeek-V3**：总参数 671B（256 个细粒度路由专家 + 1 个常驻共享专家），仅激活 **37B**。
- **前沿延伸注记（Qwen3.5 混合线性注意力）**：即便用上了 GQA + MoE，只要所有层都用标准 Softmax 注意力，KV Cache 依然随上下文长度 $L$ 线性膨胀，Prefill 依然是 $O(L^2)$。Qwen3.5 进一步采用了 **3:1 混合堆叠架构**，每 **3 层 Gated DeltaNet**（以固定大小的循环状态矩阵 $\mathbf{S}_t$ 按带门控的 Delta 规则增量更新，单步解码显存恒定 $O(1)$）搭配 **1 层标准 GQA 全注意力**（保留精确的长距离“大海捞针”检索能力），并结合部分旋转（Partial RoPE），把超长上下文的吞吐推上了新台阶。

### 6. 经典 GPT-2 到代表性现代开源大模型速查对照表

| 代表模型 | 归一化层 | 位置编码 | 前馈网络 FFN | 注意力与 KV 压缩 | 稀疏激活 / 前沿特性 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **GPT-2（2019，本章代码基线）** | Pre-LN（LayerNorm） | 可学习绝对位置（$\le 1024$） | GELU 两层 FFN（$4d$） | 标准 MHA（$1\times$ KV Cache） | 稠密 Dense（100% 激活） |
| **LLaMA-3（2024，现代稠密标杆）** | Pre-RMSNorm | RoPE（`base=500k`，长窗） | SwiGLU（$d_{\text{ff}} \approx \frac{8}{3}d$） | GQA（降 $4\times \sim 8\times$ KV） | 稠密 Dense（8B / 70B / 405B） |
| **Qwen3-30B-A3B（2025）** | Pre-RMSNorm + QK-Norm | RoPE + YaRN 外推 | SwiGLU | GQA（高吞吐分组缓存） | MoE：30.5B 总量 / 3.3B 激活 |
| **Qwen3.5-35B-A3B（2026）** | Pre-RMSNorm | 部分旋转 RoPE | SwiGLU | GQA + Gated DeltaNet（3:1 混合） | 高稀疏 MoE：35B 总量 / 3B 激活 |
| **DeepSeek-V3（671B）** | Pre-RMSNorm | 解耦 RoPE（适配 MLA） | SwiGLU | MLA 低秩潜在向量（降 90%+ KV） | MoE：671B 总量 / 37B 激活 + 共享专家 |

---

## 六、延伸思考题

下面三道题紧扣张量形状、边界反例与公式推导，建议先自己推一遍再展开参考解答。

### 思考题 1：SFT Prompt 屏蔽的“差一位”边界陷阱
在 `pretrain_and_sft.py` 的 `SFTDataset` 中，完整序列为 `seq = [<bos>, <user>, ...prompt..., <assistant>, a_1, ..., a_k, <eos>]`，记 `<assistant>` 的下标为 `assistant_pos`，正确写法是把 `labels_full[0 : assistant_pos + 1]` 全部置为 `-100`，再做错位切片 `x = seq[:-1]`、`y = labels_full[1:]`。

**问题**：如果有人手抖写错了循环边界：
1. 误写成 `for pos in range(assistant_pos):`（漏屏蔽了 `<assistant>`）；
2. 误写成 `for pos in range(assistant_pos + 2):`（多屏蔽了一位）。

错位切片后，这两种错误分别会对训练造成什么具体影响？

<details>
<summary>点击展开解答</summary>

把 `x[t] = seq[t]` 和 `y[t] = labels_full[t + 1]` 逐项对齐即可看穿边界：

1. **误写成 `range(assistant_pos)`（漏屏蔽 `labels_full[assistant_pos]`）**：
   - 此时 `labels_full[assistant_pos]` 保留了 `<assistant>` 的 token ID；
   - 错位后，在输入位置 `x[assistant_pos - 1]`（即 Prompt 的最后一个词，本样例中的 `?`）对应的标签变成 `y[assistant_pos - 1] = <assistant>`；
   - 后果：模型额外花梯度去学习“在用户问号后面生成 `<assistant>` 角色符”。虽然通常不至于让模型完全崩溃，但在推理阶段 `<assistant>` 是由模板强制拼接的，这部分监督完全无用；更糟的是，如果对话有多轮或 Prompt 结尾标点不固定，模型可能在用户还没说完时就试图吐出角色分隔符。

2. **误写成 `range(assistant_pos + 2)`（多屏蔽了 `labels_full[assistant_pos + 1]`，即 $a_1$）**：
   - 错位后，在输入位置 `x[assistant_pos] = <assistant>` 处，对应的目标变成 `y[assistant_pos] = -100`！
   - **灾难性后果**：模型在整个 SFT 训练过程中，**从来没有学过见到 `<assistant>` 之后第一个词该输出什么**（第一词 $a_1$ 的损失恒被忽略），只能学“给定 `<assistant>, a_1` 预测 $a_2$”。到了推理测试时，我们只喂到 `<assistant>` 就让它生成，首词输出完全失控（退回基座模型的自由续写），整条回答直接跑偏！这是手写 SFT 数据管道时最隐蔽的 off-by-one bug。

</details>

### 思考题 2：KV Cache 位置偏移与 BERT 的本质差异
1. 在 `GPTModel.forward` 中，当 `past_kvs` 非空、输入 `tokens` 形状为 `(B, 1)` 时，如果忘记加上 `past_len` 偏移、每一步 Decode 都把位置编码索引写成 `positions = torch.zeros((1, 1), dtype=torch.long)`，生成过程会出现什么现象？
2. BERT 和 GPT 内部都用了几乎一样的多头自注意力矩阵乘法，为什么 BERT **不能** 像 GPT 这样在末尾追加新词时直接缓存历史 `K/V` 做增量推理？

<details>
<summary>点击展开解答</summary>

1. **忘记 `past_len` 偏移的后果**：
   - 虽然新词元拼接到了 `past_k, past_v` 之后，但它的输入嵌入变成了 `token_embedding(x_t) + pos_embedding(0)`，模型会误以为每一个新生成的词元都位于句首第 0 位（原本属于 `<bos>` 的位置分布）；
   - 这会立刻破坏 `use_cache=True` 与 `use_cache=False` 的数学等价性（`verify_kv_cache_equivalence` 会直接断言失败），生成文本通常会陷入重复循环或乱码。
   - 对使用 RoPE 的现代大模型同理：Decode 第 $t$ 步必须给新生成的 $\mathbf{q}_{\text{new}}, \mathbf{k}_{\text{new}}$ 乘上旋转矩阵 $\mathbf{R}_{L_{\text{past}}}$，而不能乘 $\mathbf{R}_0 = \mathbf{I}$。

2. **为什么 BERT 不能使用 KV Cache**：
   - KV Cache 成立的唯一前提是**历史隐状态的因果不变性**：追加新词 $x_{L}$ 后，历史位置 $0 \dots L-1$ 的隐状态 $\mathbf{h}_t^{(\ell)}$ 必须保持不变；
   - BERT 采用的是**双向自注意力**（无上三角掩码），只要序列末尾新增了一个词元 $x_L$，第 1 层里前面所有历史词元 $0 \dots L-1$ 的注意力分母（Softmax 归一化项）与加权和都会因为多了一列 $x_L$ 而发生变化，进而导致第 2 层直到最后一层全部历史位置的新 $\mathbf{K}, \mathbf{V}$ 全部失效，必须整条序列从头重算。

</details>

### 思考题 3：SwiGLU 参数对齐与 MLA 的解耦 RoPE 推导
1. 设模型隐藏维为 $d$、忽略线性层偏置，请写出经典 GPT-2 两层 FFN（中间维 $4d$）与现代 SwiGLU 三矩阵 FFN（中间维 $d_{\text{ff}}$）的参数量表达式，验证 $d_{\text{ff}} = \frac{8}{3} d$ 的由来。
2. 在 DeepSeek 的 MLA 中，如果直接把标准 RoPE 施加到由潜在向量还原出的 $\mathbf{k}_j^C = \mathbf{W}^{UK}\mathbf{c}_j^{KV}$ 上，写出第 $m$ 个 Query 与第 $n$ 个 Key 的注意力点积式子，说明为什么这会破坏“将 $\mathbf{W}^{UK}$ 吸收到 $\mathbf{W}_Q$ 中”的推理加速技巧。

<details>
<summary>点击展开解答</summary>

1. **SwiGLU 隐藏维推导**：
   - 经典两层 FFN 包含升维矩阵 $\mathbf{W}_1 \in \mathbb{R}^{d \times 4d}$ 和降维矩阵 $\mathbf{W}_2 \in \mathbb{R}^{4d \times d}$，总参数量为：
     $$P_{\text{FFN}} = d \cdot 4d + 4d \cdot d = 8d^2$$
   - SwiGLU 包含门控矩阵 $\mathbf{W}_{\text{gate}} \in \mathbb{R}^{d \times d_{\text{ff}}}$、上投影矩阵 $\mathbf{W}_{\text{up}} \in \mathbb{R}^{d \times d_{\text{ff}}}$ 和下投影矩阵 $\mathbf{W}_{\text{down}} \in \mathbb{R}^{d_{\text{ff}} \times d}$，总参数量为：
     $$P_{\text{SwiGLU}} = 3 \cdot d \cdot d_{\text{ff}}$$
   - 令 $P_{\text{SwiGLU}} = P_{\text{FFN}}$，即 $3 d \cdot d_{\text{ff}} = 8d^2 \implies d_{\text{ff}} = \frac{8}{3} d$。

2. **标准 RoPE 破坏 MLA 矩阵吸收的原因**：
   - 不加 RoPE 时，内容支路点积满足矩阵乘法结合律：
     $$\mathbf{q}_m^\top \mathbf{k}_n^C = (\mathbf{W}_Q \mathbf{h}_m)^\top (\mathbf{W}^{UK} \mathbf{c}_n^{KV}) = \mathbf{h}_m^\top \underbrace{\left(\mathbf{W}_Q^\top \mathbf{W}^{UK}\right)}_{\text{与位置无关的静态合并矩阵}} \mathbf{c}_n^{KV}$$
     因此推理时可以提前把 $\mathbf{W}_Q^\top \mathbf{W}^{UK}$ 合并，只需缓存低维 $\mathbf{c}_n^{KV}$ 并直接做点积，不必显式恢复 $\mathbf{k}_n^C$。
   - 若强行在 $\mathbf{k}_n^C$ 上直接施加 RoPE，点积变成：
     $$(\mathbf{R}_m \mathbf{W}_Q \mathbf{h}_m)^\top (\mathbf{R}_n \mathbf{W}^{UK} \mathbf{c}_n^{KV}) = \mathbf{h}_m^\top \mathbf{W}_Q^\top \mathbf{R}_{n-m} \mathbf{W}^{UK} \mathbf{c}_n^{KV}$$
     中间夹了一个**随相对位置 $(n-m)$ 动态变化的旋转矩阵 $\mathbf{R}_{n-m}$**！因为矩阵乘法不满足交换律，$\mathbf{W}_Q^\top$ 和 $\mathbf{W}^{UK}$ 被 $\mathbf{R}_{n-m}$ 隔开，无法合并成一个静态权重矩阵；推理时被迫对每个历史位置 $n$ 重新显式算一遍 $\mathbf{W}^{UK}\mathbf{c}_n^{KV}$，MLA 的显存与计算优势会大打折扣。
   - DeepSeek 的解法**解耦 RoPE（Decoupled RoPE）**因此水到渠成：内容支路 $\mathbf{q}_m^C, \mathbf{k}_n^C$ 不加 RoPE，照常做矩阵吸收；位置信息交给一条极窄的独立支路 $\mathbf{q}_m^R, \mathbf{k}_n^R \in \mathbb{R}^{d_R}$ 单独施加 RoPE，两路点积相加即可：
     $$\text{score}_{m, n} = (\mathbf{q}_m^C)^\top \mathbf{k}_n^C + (\mathbf{R}_m \mathbf{q}_m^R)^\top (\mathbf{R}_n \mathbf{k}_n^R)$$

</details>
