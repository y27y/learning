"""
从 Transformer 到 BERT：基于纯 PyTorch 的基础 BERT 框架实现。

【与刚学完的 Transformer (Encoder-Decoder) 的核心区别】
1. 架构取舍：BERT (Bidirectional Encoder Representations from Transformers)
   只保留了 Transformer 的【编码器 (Encoder)】，丢弃了解码器 (Decoder)。
   因为 BERT 的目标是学习“双向上下文语义表示”，每个词元在自注意力中都可以同时看到
   左侧和右侧的所有有效词元，因此只需要 Padding Mask，不需要 Decoder 的因果掩码 (Causal Mask)。
2. 输入表示：Transformer 使用「词嵌入 * sqrt(d_model) + 固定正弦余弦位置编码」；
   BERT 使用「词元嵌入 + 段嵌入 (Segment Embedding) + 可学习位置嵌入」三者相加，再做 LayerNorm + Dropout。
3. 激活函数：前馈网络 (FFN) 中的激活函数从 ReLU 换成了更平滑的 GELU。
4. 预训练范式：Transformer 在机器翻译中是监督训练；
   BERT 通过两个无须人工标注的自监督任务进行预训练：
   - MLM (Masked Language Modeling，掩码语言模型)：随机遮住部分词元，利用双向上下文填空；
   - NSP (Next Sentence Prediction，下一句预测)：判断句对中的句 B 是否是句 A 的真实下一句。
"""

import math
from typing import List, Optional, Tuple

import torch
from torch import nn


# =====================================================================
# 1. 输入格式构造工具（单句 / 句对拼接 + 段索引生成）
# =====================================================================
def get_tokens_and_segments(
    tokens_a: List[str], tokens_b: Optional[List[str]] = None
) -> Tuple[List[str], List[int]]:
    """
    将单句或句对组装成 BERT 规定的标准输入格式，并生成对应的段索引 (segments)。

    - 单句格式: [<cls>, a1, a2, ..., <sep>]
      segments: [  0  ,  0,  0, ...,   0  ]
    - 句对格式: [<cls>, a1, a2, ..., <sep>, b1, b2, ..., <sep>]
      segments: [  0  ,  0,  0, ...,   0  ,  1,  1, ...,   1  ]

    为什么需要 <cls> 和 <sep>？
    - <cls> (Classification token)：固定放在第 0 位，没有先验词义，通过多层双向自注意力
      聚合整条序列的全局信息，用于句级分类任务（如预训练的 NSP、下游情感分析等）。
    - <sep> (Separator token)：用于告诉模型句子 A 在哪里结束、句子 B 从哪里开始。
    """
    tokens = ["<cls>"] + tokens_a + ["<sep>"]
    # 0 表示属于第一句（句 A，包含句首 <cls> 和第一个 <sep>）
    segments = [0] * (len(tokens_a) + 2)

    if tokens_b is not None:
        tokens += tokens_b + ["<sep>"]
        # 1 表示属于第二句（句 B，包含句尾 <sep>）
        segments += [1] * (len(tokens_b) + 1)

    return tokens, segments


# =====================================================================
# 2. BERT 嵌入层（词元嵌入 + 段嵌入 + 可学习位置嵌入）
# =====================================================================
class BERTEmbedding(nn.Module):
    """
    BERT 输入嵌入层。

    对比刚学完的 Transformer：
    1. 多了 segment_embedding：因为 BERT 常处理“句对”（问答、自然语言推理、NSP），
       需要显式区分每个词元来自句 A (0) 还是句 B (1)。
    2. 位置编码改为【可学习参数】nn.Embedding(max_len, d_model)，而非固定 sin/cos 公式。
       - 优点：在预训练数据充足时表达更灵活；
       - 代价：推理时的序列长度严格不能超过预设的 max_len（BERT 原论文为 512）。
    3. 注意这里没有像 Transformer.py 那样把 token_embedding 乘以 sqrt(d_model)：
       因为三种嵌入都是同尺度初始化的可学习参数，相加后立刻经过 LayerNorm 归一化。
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        max_len: int = 512,
        dropout: float = 0.1,
        pad_idx: int = 0,
    ):
        super().__init__()
        self.max_len = max_len
        # padding_idx 保证 <pad> 对应的词向量恒为全 0 且不更新（工程上的好习惯）
        self.token_embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_idx)
        # 段词表大小为 2：0 代表句 A，1 代表句 B
        self.segment_embedding = nn.Embedding(2, d_model)
        # 可学习位置嵌入：索引范围 0 ~ max_len - 1
        self.pos_embedding = nn.Embedding(max_len, d_model)

        self.layer_norm = nn.LayerNorm(d_model, eps=1e-12)
        self.dropout = nn.Dropout(dropout)

    def forward(self, tokens: torch.Tensor, segments: torch.Tensor) -> torch.Tensor:
        """
        参数:
            tokens:   (B, L) 词元索引张量，dtype=torch.long
            segments: (B, L) 段索引张量（0 或 1），dtype=torch.long
        返回:
            embeddings: (B, L, d_model)
        """
        batch_size, seq_len = tokens.shape
        if seq_len > self.max_len:
            raise ValueError(
                f"输入序列长度 {seq_len} 超过了 BERT 可学习位置编码的最大长度 {self.max_len}"
            )

        # 生成位置索引: (1, L) -> 广播到 (B, L)
        positions = torch.arange(seq_len, dtype=torch.long, device=tokens.device).unsqueeze(0)

        # 三种嵌入形状均为 (B, L, d_model)（pos_embedding 为 (1, L, d_model) 会自动按 batch 广播）
        x = (
            self.token_embedding(tokens)
            + self.segment_embedding(segments)
            + self.pos_embedding(positions)
        )
        # 先 LayerNorm 再 Dropout（与 BERT 原论文实现一致）
        return self.dropout(self.layer_norm(x))


# =====================================================================
# 3. BERT 编码器层（双向多头自注意力 + GELU 前馈网络 + Post-LN）
# =====================================================================
class MultiHeadSelfAttention(nn.Module):
    """
    双向多头自注意力（Multi-Head Self-Attention）。

    与你之前手写的 multihead_attention.py 原理完全一致，区别在于：
    1. 自注意力中 Q、K、V 全部来自同一个输入 X；
    2. 因为是 BERT 编码器，只施加 key_padding_mask 屏蔽 <pad> 位置，
       【不施加】解码器里的上三角因果掩码，因此每个位置都能看见整句的左右上下文。
    """

    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(f"d_model ({d_model}) 必须能被 num_heads ({num_heads}) 整除")

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_head = d_model // num_heads

        # 一次性把所有头的投影合并在同一个线性层中（等价于每个头分别投影再拼接）
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
        self.attn_dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        参数:
            x: (B, L, d_model)
            key_padding_mask: (B, L) 布尔张量，True 表示该位置是 <pad>，在注意力计算中被屏蔽。
                              （与 Transformer.py 中 PyTorch 原生约定保持一致；
                               注意 HuggingFace 中常见 attention_mask 是 1=有效/0=填充，语义正好相反）
        返回:
            out: (B, L, d_model)
        """
        B, L, _ = x.shape

        # 1. 线性投影并拆分为多头:
        #    (B, L, d_model) -> (B, L, H, d_head) -> (B, H, L, d_head)
        q = self.W_q(x).view(B, L, self.num_heads, self.d_head).transpose(1, 2)
        k = self.W_k(x).view(B, L, self.num_heads, self.d_head).transpose(1, 2)
        v = self.W_v(x).view(B, L, self.num_heads, self.d_head).transpose(1, 2)

        # 2. 缩放点积注意力分数: (B, H, L, d_head) @ (B, H, d_head, L) -> (B, H, L, L)
        #    scores[b, h, i, j] 表示第 i 个词元（Query）对第 j 个词元（Key）的关注度
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head)

        # 3. 屏蔽 <pad> 作为 Key 的位置（防止有效词元把注意力权重分配给无意义的填充位）
        if key_padding_mask is not None:
            # key_padding_mask: (B, L) -> (B, 1, 1, L)
            # 广播到 (B, H, L, L)：对每个头、每个 Query 位置，屏蔽掉所有为 <pad> 的 Key 列
            mask = key_padding_mask.unsqueeze(1).unsqueeze(2)
            scores = scores.masked_fill(mask, float("-inf"))

        # 4. 对 Key 维度（最后一维）做 softmax，得到注意力权重: (B, H, L, L)
        attn_weights = torch.softmax(scores, dim=-1)
        attn_weights = self.attn_dropout(attn_weights)

        # 5. 加权求和 Value: (B, H, L, L) @ (B, H, L, d_head) -> (B, H, L, d_head)
        context = torch.matmul(attn_weights, v)

        # 6. 合并多头: (B, H, L, d_head) -> (B, L, H, d_head) -> (B, L, d_model)
        #    transpose 后张量在内存中不连续，需 contiguous() 再 reshape/view
        context = context.transpose(1, 2).contiguous().view(B, L, self.d_model)
        return self.W_o(context)


class PositionWiseFFN(nn.Module):
    """
    基于位置的前馈神经网络（Position-Wise Feed-Forward Network）。
    对序列中每个位置的 d_model 维向量独立施加相同的两层 MLP。

    对比 Transformer：
    - 维度规律保持一致：通常 ffn_hidden = 4 * d_model（如 BERT-Base 为 768 -> 3072 -> 768）；
    - 激活函数从 ReLU 换成了 GELU（Gaussian Error Linear Unit，高斯误差线性单元），
      在负半轴保留了平滑的微小梯度，实践中被证明在语言模型上表现优于 ReLU。
    """

    def __init__(self, d_model: int, ffn_hidden: int):
        super().__init__()
        self.dense1 = nn.Linear(d_model, ffn_hidden)
        self.activation = nn.GELU()
        self.dense2 = nn.Linear(ffn_hidden, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # (B, L, d_model) -> (B, L, ffn_hidden) -> (B, L, d_model)
        return self.dense2(self.activation(self.dense1(x)))


class BertEncoderLayer(nn.Module):
    """
    单个 BERT 编码器块（本质上就是一个使用 GELU 的 Transformer Encoder Block）。

    结构为经典的 Post-LN（先残差相加，再 LayerNorm，与原始 Transformer 和 BERT 论文一致）：
        X -> MultiHeadSelfAttention -> Dropout -> Add & LayerNorm
          -> PositionWiseFFN        -> Dropout -> Add & LayerNorm

    提示：在工程中，这一整块等价于 PyTorch 官方提供的
    `nn.TransformerEncoderLayer(d_model, num_heads, ffn_hidden, dropout, activation="gelu", batch_first=True)`。
    这里手写展开，是为了让你能直观看到每一步的张量形状和双向掩码的传递。
    """

    def __init__(self, d_model: int, num_heads: int, ffn_hidden: int, dropout: float = 0.1):
        super().__init__()
        self.self_attn = MultiHeadSelfAttention(d_model, num_heads, dropout)
        self.dropout1 = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_model, eps=1e-12)

        self.ffn = PositionWiseFFN(d_model, ffn_hidden)
        self.dropout2 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model, eps=1e-12)

    def forward(
        self,
        x: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # 子层 1：双向多头自注意力 + 残差连接 + 层归一化
        attn_out = self.self_attn(x, key_padding_mask=key_padding_mask)
        x = self.norm1(x + self.dropout1(attn_out))

        # 子层 2：逐位置前馈网络 + 残差连接 + 层归一化
        ffn_out = self.ffn(x)
        x = self.norm2(x + self.dropout2(ffn_out))
        return x  # (B, L, d_model)


class BERTEncoder(nn.Module):
    """BERT 主干编码器：嵌入层 + N 层堆叠的 BertEncoderLayer"""

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        num_heads: int,
        ffn_hidden: int,
        num_layers: int,
        max_len: int = 512,
        dropout: float = 0.1,
        pad_idx: int = 0,
    ):
        super().__init__()
        self.embedding = BERTEmbedding(vocab_size, d_model, max_len, dropout, pad_idx)
        self.layers = nn.ModuleList(
            [
                BertEncoderLayer(d_model, num_heads, ffn_hidden, dropout)
                for _ in range(num_layers)
            ]
        )

    def forward(
        self,
        tokens: torch.Tensor,
        segments: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # 1. 输入嵌入: (B, L) -> (B, L, d_model)
        x = self.embedding(tokens, segments)
        # 2. 逐层提取越来越高阶的双向上下文表示: 形状始终保持 (B, L, d_model)
        for layer in self.layers:
            x = layer(x, key_padding_mask=key_padding_mask)
        return x


# =====================================================================
# 4. BERT 的两大自监督预训练任务头（MLM & NSP）
# =====================================================================
class MaskLM(nn.Module):
    """
    预训练任务 1：掩码语言模型（Masked Language Modeling, MLM）预测头。

    核心思想：
    - 传统单向语言模型（如 GPT / RNN）通过“前文预测下一个词”来训练；
      但 BERT 是双向的，如果直接预测当前词，模型只需从自注意力里“偷看”自己就能作弊。
    - 因此 BERT 随机挑出约 15% 的词元进行遮蔽（原论文采用 80% 替换为 <mask>、
      10% 替换为随机词、10% 保持原词，防止模型在微调阶段因为见不到 <mask> 而水土不服），
      然后只针对这些【被挑出来的位置】预测原词。

    注：原论文中最后一层 `Linear(d_model, vocab_size)` 的权重矩阵与输入端 `token_embedding`
    是共享的（Weight Tying），以大幅减少参数量；这里为结构清晰先独立定义。
    """

    def __init__(self, vocab_size: int, d_model: int):
        super().__init__()
        # 与 BERT 原论文 BertLMPredictionHead 一致：Linear -> GELU -> LayerNorm -> Linear(vocab_size)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model, eps=1e-12),
            nn.Linear(d_model, vocab_size),
        )

    def forward(
        self, encoded_x: torch.Tensor, pred_positions: torch.Tensor
    ) -> torch.Tensor:
        """
        参数:
            encoded_x:      (B, L, d_model) 编码器输出的全部位置隐状态
            pred_positions: (B, num_preds)  每个样本中被掩码、需要预测的位置索引
        返回:
            mlm_logits:     (B, num_preds, vocab_size) 每个待预测位置在词表上的未归一化得分
        """
        batch_size = encoded_x.size(0)
        # 利用 PyTorch 高级索引 + 广播机制，精确抽取待预测位置的特征向量：
        # batch_idx 形状 (B, 1)，pred_positions 形状 (B, num_preds)
        # 二者广播配对后，masked_x[b, k, :] = encoded_x[b, pred_positions[b, k], :]
        batch_idx = torch.arange(batch_size, device=encoded_x.device).unsqueeze(1)
        masked_x = encoded_x[batch_idx, pred_positions]  # (B, num_preds, d_model)

        return self.mlp(masked_x)  # (B, num_preds, vocab_size)


class NextSentencePred(nn.Module):
    """
    预训练任务 2：下一句预测（Next Sentence Prediction, NSP）分类头。

    核心思想：
    - 仅靠词级别的 MLM 难以充分学习句子间的逻辑衔接关系（如问答、自然语言推理）。
    - BERT 取句首 <cls> 位置（索引 0）经过编码后的表示，通过一个二分类器判断：
      句 B 是句 A 在原文中的真实下一句（标签 1），还是随机抽取的无关句子（标签 0）。

    补充思考：
    - 后续研究（如 RoBERTa）发现，由于随机抽取的负样本往往来自完全不同的主题文档，
      NSP 任务偏简单（模型靠主题词差异就能猜对），去掉 NSP 并增加单次输入的上下文长度
      反而能提升效果。但在学习经典 BERT 框架和 d2l 教材时，NSP 仍是标准组成部分。
    """

    def __init__(self, d_model: int):
        super().__init__()
        # 对应 BERT 原论文的 BertPooler（提取 <cls> 的句级特征，下游微调时也可复用）
        self.pooler = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.Tanh(),
        )
        # 二分类：0 = 非下一句，1 = 是下一句
        self.classifier = nn.Linear(d_model, 2)

    def forward(self, cls_hidden: torch.Tensor) -> torch.Tensor:
        """
        参数:
            cls_hidden: (B, d_model) 编码器输出的第 0 位（<cls>）隐状态
        返回:
            nsp_logits: (B, 2)
        """
        pooled = self.pooler(cls_hidden)  # (B, d_model)
        return self.classifier(pooled)    # (B, 2)


# =====================================================================
# 5. 完整 BERT 模型封装
# =====================================================================
class BERTModel(nn.Module):
    """
    将 BERTEncoder 与预训练任务头（MLM + NSP）组装为完整的 BERT 模型。

    使用方式：
    - 预训练阶段：传入 pred_positions，同时输出 encoded_x、mlm_logits 和 nsp_logits，
      联合优化 total_loss = mlm_loss + nsp_loss。
    - 下游微调阶段：不传 pred_positions（为 None），直接使用 encoded_x：
      * 句级分类任务（如情感分析）：取 encoded_x[:, 0, :]（<cls> 向量）接新的分类头；
      * 词级标注任务（如命名实体识别 NER）：对每个 token 的 encoded_x[:, t, :] 接分类头。
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 128,
        num_heads: int = 4,
        ffn_hidden: int = 512,
        num_layers: int = 2,
        max_len: int = 512,
        dropout: float = 0.1,
        pad_idx: int = 0,
    ):
        super().__init__()
        self.pad_idx = pad_idx
        self.encoder = BERTEncoder(
            vocab_size=vocab_size,
            d_model=d_model,
            num_heads=num_heads,
            ffn_hidden=ffn_hidden,
            num_layers=num_layers,
            max_len=max_len,
            dropout=dropout,
            pad_idx=pad_idx,
        )
        self.mlm = MaskLM(vocab_size, d_model)
        self.nsp = NextSentencePred(d_model)
        self._init_weights()

    def _init_weights(self):
        """采用 BERT 原论文推荐的权重初始化：均值 0、标准差 0.02 的正态分布"""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.padding_idx is not None:
                    module.weight.data[module.padding_idx].zero_()
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(
        self,
        tokens: torch.Tensor,
        segments: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
        pred_positions: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
        """
        参数:
            tokens:           (B, L) 词元索引
            segments:         (B, L) 段索引（0/1）
            key_padding_mask: (B, L) 布尔掩码，True 代表 <pad>；若不传则自动根据 pad_idx 推断
            pred_positions:   (B, num_preds) MLM 待预测位置索引；微调或特征提取时可为 None
        返回:
            encoded_x:  (B, L, d_model)               所有词元的双向上下文表示
            mlm_logits: (B, num_preds, vocab_size) 或 None
            nsp_logits: (B, 2)
        """
        if key_padding_mask is None:
            key_padding_mask = tokens == self.pad_idx

        # 1. 通过双向 Transformer 编码器提取所有词元的上下文表征
        encoded_x = self.encoder(tokens, segments, key_padding_mask=key_padding_mask)

        # 2. MLM 预测（仅在传入待预测位置时计算）
        mlm_logits = (
            self.mlm(encoded_x, pred_positions) if pred_positions is not None else None
        )

        # 3. NSP 预测：取出第 0 个位置（<cls>）对应的隐状态 (B, d_model)
        nsp_logits = self.nsp(encoded_x[:, 0, :])

        return encoded_x, mlm_logits, nsp_logits


# =====================================================================
# 6. 最小可运行示例：演示输入构造、形状变化与联合预训练前向/反向传播
# =====================================================================
if __name__ == "__main__":
    torch.manual_seed(42)

    # ---- 6.1 构建一个极简演示词表（保留词元放在最前面）----
    special_tokens = ["<pad>", "<unk>", "<cls>", "<sep>", "<mask>"]
    words = [
        "transformer", "uses", "self", "attention", "bert", "only",
        "keeps", "the", "encoder", "today", "weather", "is", "sunny",
    ]
    vocab_list = special_tokens + words
    token_to_idx = {tok: idx for idx, tok in enumerate(vocab_list)}
    pad_idx = token_to_idx["<pad>"]
    mask_idx = token_to_idx["<mask>"]

    # ---- 6.2 构造一个包含 2 条样本的迷你批次（展示正/负句对与不等长填充）----
    # 样本 0：真实相邻句对（nsp_label = 1）
    s0_tokens, s0_segments = get_tokens_and_segments(
        ["transformer", "uses", "self", "attention"],
        ["bert", "only", "keeps", "the", "encoder"],
    )
    # 样本 1：无关句对（nsp_label = 0），且比样本 0 短，用于触发 <pad> 填充
    s1_tokens, s1_segments = get_tokens_and_segments(
        ["bert", "keeps", "encoder"],
        ["today", "weather", "is", "sunny"],
    )

    print("样本 0 拼接结果:", s0_tokens)
    print("样本 0 段索引  :", s0_segments)

    # 转为整数索引并填充到同一批次最大长度 L
    batch_token_ids = [[token_to_idx[t] for t in s0_tokens], [token_to_idx[t] for t in s1_tokens]]
    batch_segments = [s0_segments, s1_segments]
    max_seq_len = max(len(seq) for seq in batch_token_ids)

    for i in range(len(batch_token_ids)):
        pad_len = max_seq_len - len(batch_token_ids[i])
        batch_token_ids[i] += [pad_idx] * pad_len
        # <pad> 位置的 segment 填 0 即可，注意力计算中会被 key_padding_mask 彻底屏蔽
        batch_segments[i] += [0] * pad_len

    tokens_tensor = torch.tensor(batch_token_ids, dtype=torch.long)     # (B=2, L=12)
    segments_tensor = torch.tensor(batch_segments, dtype=torch.long)    # (B=2, L=12)
    nsp_labels = torch.tensor([1, 0], dtype=torch.long)                 # (B=2,)

    # ---- 6.3 手动构造 MLM 掩码任务（演示不同样本掩码个数不同时如何用 -100 对齐）----
    # 样本 0 遮住索引 3 ("self") 和索引 10 ("encoder") -> 2 个待预测位
    # 样本 1 只遮住索引 2 ("keeps") -> 1 个待预测位，第 2 个槽位填 0 且标签设为 -100（不计入损失）
    pred_positions = torch.tensor([[3, 10], [2, 0]], dtype=torch.long)  # (B=2, num_preds=2)
    mlm_labels = torch.tensor(
        [
            [tokens_tensor[0, 3].item(), tokens_tensor[0, 10].item()],
            [tokens_tensor[1, 2].item(), -100],  # -100 是 CrossEntropyLoss 默认忽略的标签
        ],
        dtype=torch.long,
    )

    # 将被遮住的位置替换为 <mask>（真实预训练时这里会按 80% / 10% / 10% 概率处理）
    masked_tokens = tokens_tensor.clone()
    masked_tokens[0, 3] = mask_idx
    masked_tokens[0, 10] = mask_idx
    masked_tokens[1, 2] = mask_idx

    # ---- 6.4 实例化微型 BERT（超参数缩小方便本地测试；BERT-Base 为 d=768, H=12, ffn=3072, L=12）----
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = BERTModel(
        vocab_size=len(vocab_list),
        d_model=64,
        num_heads=4,
        ffn_hidden=256,
        num_layers=2,
        max_len=128,
        dropout=0.1,
        pad_idx=pad_idx,
    ).to(device)

    masked_tokens = masked_tokens.to(device)
    segments_tensor = segments_tensor.to(device)
    pred_positions = pred_positions.to(device)
    mlm_labels = mlm_labels.to(device)
    nsp_labels = nsp_labels.to(device)

    # ---- 6.5 前向传播与形状检查 ----
    encoded_x, mlm_logits, nsp_logits = model(
        masked_tokens, segments_tensor, pred_positions=pred_positions
    )
    print("\n=== 前向传播张量形状检查 ===")
    print(f"输入 tokens 形状     : {tuple(masked_tokens.shape)}  -> (B, L)")
    print(f"编码器输出 encoded_x : {tuple(encoded_x.shape)}  -> (B, L, d_model)")
    print(f"MLM 输出 mlm_logits  : {tuple(mlm_logits.shape)}  -> (B, num_preds, vocab_size)")
    print(f"NSP 输出 nsp_logits  : {tuple(nsp_logits.shape)}  -> (B, 2)")

    # ---- 6.6 联合预训练损失计算与反向传播验证 ----
    # CrossEntropyLoss 默认 ignore_index=-100，自动跳过 MLM 的无效填充预测槽位
    criterion = nn.CrossEntropyLoss(ignore_index=-100)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)

    print("\n=== 迷你批次联合预训练演示（验证前向、损失与反向传播） ===")
    model.train()
    for step in range(1, 21):
        optimizer.zero_grad()
        _, mlm_logits, nsp_logits = model(
            masked_tokens, segments_tensor, pred_positions=pred_positions
        )
        # MLM 损失: 将 (B, num_preds, V) 展平为 (B * num_preds, V)
        mlm_loss = criterion(mlm_logits.reshape(-1, len(vocab_list)), mlm_labels.reshape(-1))
        # NSP 损失: (B, 2) vs (B,)
        nsp_loss = criterion(nsp_logits, nsp_labels)
        # BERT 预训练总损失 = MLM 损失 + NSP 损失
        total_loss = mlm_loss + nsp_loss

        total_loss.backward()
        optimizer.step()

        if step in (1, 10, 20):
            print(
                f"step {step:2d} | total_loss={total_loss.item():.4f} "
                f"(mlm={mlm_loss.item():.4f}, nsp={nsp_loss.item():.4f})"
            )
