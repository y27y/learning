"""
BERT 核心模型模块（同时支持「预训练」与「下游任务微调」）。

设计思路：
为了直观体现 BERT“同一套主干、换头适配不同阶段”的核心思想，本文件将模型拆成三层：
1. 共享主干（Backbone）：
   - BERTEmbedding      : 词元嵌入 + 段嵌入 + 可学习位置嵌入 -> LayerNorm -> Dropout
   - BERTEncoder        : N 层双向 Transformer Encoder（无因果掩码，使用 GELU 激活）
   - BertPooler         : 提取第 0 位 <cls> 隐状态并做 Linear + Tanh，得到整句语义向量
2. 预训练任务头（仅预训练阶段使用）：
   - MaskLM             : 掩码语言模型头，预测被遮挡位置的原词
   - NextSentencePred   : 下一句预测头，二分类判断句 B 是否紧跟句 A
   -> 组装为 BERTForPreTraining
3. 下游微调任务头（微调阶段替换掉预训练头）：
   - 分类线性层         : 接在 BertPooler 输出后，对整句做情感分类
   -> 组装为 BERTForSequenceClassification（加载预训练好的 encoder + pooler 权重）
"""

import collections
import math
from typing import Dict, List, Optional, Tuple

import torch
from torch import nn


# =====================================================================
# 1. 词表与 BERT 标准输入构造工具
# =====================================================================
class Vocab:
    """简易词表：实现词元（token）与整数 ID 的双向映射"""

    # BERT 必备的 5 个特殊词元，固定占据索引 0~4，便于在模型中直接引用
    SPECIAL_TOKENS = ["<pad>", "<unk>", "<cls>", "<sep>", "<mask>"]

    def __init__(self, tokenized_lines: List[List[str]], min_freq: int = 1):
        counter = collections.Counter(
            tok for line in tokenized_lines for tok in line
        )
        self.idx_to_token = list(self.SPECIAL_TOKENS)
        self.token_to_idx: Dict[str, int] = {
            tok: idx for idx, tok in enumerate(self.idx_to_token)
        }

        # 按词频从高到低加入普通词元
        for tok, freq in sorted(counter.items(), key=lambda x: (-x[1], x[0])):
            if freq < min_freq:
                continue
            if tok not in self.token_to_idx:
                self.idx_to_token.append(tok)
                self.token_to_idx[tok] = len(self.idx_to_token) - 1

    def __len__(self) -> int:
        return len(self.idx_to_token)

    def __getitem__(self, tokens):
        if isinstance(tokens, str):
            return self.token_to_idx.get(tokens, self.unk_idx)
        return [self[t] for t in tokens]

    def to_tokens(self, indices):
        if isinstance(indices, int):
            return self.idx_to_token[indices]
        return [self.idx_to_token[i] for i in indices]

    @property
    def pad_idx(self) -> int:
        return 0

    @property
    def unk_idx(self) -> int:
        return 1

    @property
    def cls_idx(self) -> int:
        return 2

    @property
    def sep_idx(self) -> int:
        return 3

    @property
    def mask_idx(self) -> int:
        return 4


def get_tokens_and_segments(
    tokens_a: List[str], tokens_b: Optional[List[str]] = None
) -> Tuple[List[str], List[int]]:
    """
    构造 BERT 规定的单句或句对输入格式，以及对应的段索引 (segments)。

    - 单句（常用于下游情感分析/文本分类微调）:
      tokens   = [<cls>, a1, a2, ..., <sep>]
      segments = [  0  ,  0,  0, ...,   0  ]
    - 句对（常用于预训练 NSP、自然语言推理、问答）:
      tokens   = [<cls>, a1, a2, ..., <sep>, b1, b2, ..., <sep>]
      segments = [  0  ,  0,  0, ...,   0  ,  1,  1, ...,   1  ]
    """
    tokens = ["<cls>"] + list(tokens_a) + ["<sep>"]
    segments = [0] * (len(tokens_a) + 2)
    if tokens_b is not None:
        tokens += list(tokens_b) + ["<sep>"]
        segments += [1] * (len(tokens_b) + 1)
    return tokens, segments


# =====================================================================
# 2. BERT 共享主干（Embedding + 双向 Transformer Encoder + Pooler）
# =====================================================================
class BERTEmbedding(nn.Module):
    """
    BERT 嵌入层：词元嵌入 + 段嵌入 + 可学习位置嵌入 -> LayerNorm -> Dropout。

    与刚学完的 Transformer 对比：
    - 多了 segment_embedding，用于区分句 A (0) 和句 B (1)；
    - 位置编码从固定的正弦/余弦公式换成可学习的 nn.Embedding(max_len, d_model)；
    - 不再乘以 sqrt(d_model)，三者直接相加后立刻经过 LayerNorm 稳定数值尺度。
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        max_len: int = 128,
        dropout: float = 0.1,
        pad_idx: int = 0,
    ):
        super().__init__()
        self.max_len = max_len
        self.token_embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_idx)
        self.segment_embedding = nn.Embedding(2, d_model)
        self.pos_embedding = nn.Embedding(max_len, d_model)
        self.layer_norm = nn.LayerNorm(d_model, eps=1e-12)
        self.dropout = nn.Dropout(dropout)

    def forward(self, tokens: torch.Tensor, segments: torch.Tensor) -> torch.Tensor:
        # tokens, segments: (B, L) -> 输出: (B, L, d_model)
        seq_len = tokens.size(1)
        if seq_len > self.max_len:
            raise ValueError(f"序列长度 {seq_len} 超过最大位置编码长度 {self.max_len}")

        # positions: (1, L)，相加时自动沿 batch 维广播到 (B, L, d_model)
        positions = torch.arange(seq_len, dtype=torch.long, device=tokens.device).unsqueeze(0)
        x = (
            self.token_embedding(tokens)
            + self.segment_embedding(segments)
            + self.pos_embedding(positions)
        )
        return self.dropout(self.layer_norm(x))


class MultiHeadSelfAttention(nn.Module):
    """
    双向多头自注意力（无因果掩码，只屏蔽 <pad> 位置）。

    与 Transformer Decoder 的自注意力区别：
    Decoder 需要上三角因果掩码防止“偷看未来”；
    BERT 只保留 Encoder，目标是双向上下文理解，所以每个非 <pad> 词元都能看到左右两侧所有有效词元。
    """

    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(f"d_model ({d_model}) 必须能被 num_heads ({num_heads}) 整除")
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_head = d_model // num_heads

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
        # x: (B, L, d_model); key_padding_mask: (B, L), True 表示该位置是 <pad>
        B, L, _ = x.shape

        # 拆成多头: (B, L, d_model) -> (B, H, L, d_head)
        q = self.W_q(x).view(B, L, self.num_heads, self.d_head).transpose(1, 2)
        k = self.W_k(x).view(B, L, self.num_heads, self.d_head).transpose(1, 2)
        v = self.W_v(x).view(B, L, self.num_heads, self.d_head).transpose(1, 2)

        # 缩放点积注意力分数: (B, H, L, L)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head)

        if key_padding_mask is not None:
            # (B, L) -> (B, 1, 1, L)，屏蔽所有作为 Key 的 <pad> 列
            scores = scores.masked_fill(key_padding_mask[:, None, None, :], float("-inf"))

        attn_weights = self.attn_dropout(torch.softmax(scores, dim=-1))
        # 加权汇总 Value: (B, H, L, d_head)
        context = torch.matmul(attn_weights, v)
        # 拼回多头: (B, H, L, d_head) -> (B, L, d_model)
        context = context.transpose(1, 2).contiguous().view(B, L, self.d_model)
        return self.W_o(context)


class PositionWiseFFN(nn.Module):
    """逐位置前馈网络：与 Transformer 相比激活函数由 ReLU 换成了 GELU"""

    def __init__(self, d_model: int, ffn_hidden: int):
        super().__init__()
        self.dense1 = nn.Linear(d_model, ffn_hidden)
        self.act = nn.GELU()
        self.dense2 = nn.Linear(ffn_hidden, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dense2(self.act(self.dense1(x)))


class BertEncoderLayer(nn.Module):
    """单个 BERT 编码器层（Post-LN 结构：先残差相加，再 LayerNorm）"""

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
        x = self.norm1(x + self.dropout1(self.self_attn(x, key_padding_mask)))
        x = self.norm2(x + self.dropout2(self.ffn(x)))
        return x


class BERTEncoder(nn.Module):
    """BERT 核心编码器主干：BERTEmbedding + N 层 BertEncoderLayer"""

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        num_heads: int,
        ffn_hidden: int,
        num_layers: int,
        max_len: int = 128,
        dropout: float = 0.1,
        pad_idx: int = 0,
    ):
        super().__init__()
        self.pad_idx = pad_idx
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
        if key_padding_mask is None:
            key_padding_mask = tokens == self.pad_idx
        x = self.embedding(tokens, segments)
        for layer in self.layers:
            x = layer(x, key_padding_mask=key_padding_mask)
        return x  # (B, L, d_model)


class BertPooler(nn.Module):
    """
    句级池化层：取出第 0 位 <cls> 的隐状态，再做一次 Linear + Tanh 变换。
    该模块在预训练的 NSP 任务中就会被训练，下游句级分类微调时可直接复用其权重。
    """

    def __init__(self, d_model: int):
        super().__init__()
        self.dense = nn.Linear(d_model, d_model)
        self.activation = nn.Tanh()

    def forward(self, encoded_x: torch.Tensor) -> torch.Tensor:
        # encoded_x: (B, L, d_model) -> 取出 <cls> 位置 (B, d_model)
        cls_token_tensor = encoded_x[:, 0, :]
        return self.activation(self.dense(cls_token_tensor))


def init_bert_weights(module: nn.Module) -> None:
    """BERT 原论文权重初始化：Linear/Embedding 用 N(0, 0.02)，LayerNorm 用 1/0"""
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


# =====================================================================
# 3. 阶段一专用：BERT 预训练模型（主干 + MLM 头 + NSP 头）
# =====================================================================
class MaskLMHead(nn.Module):
    """掩码语言模型（MLM）预测头：只针对被遮挡位置预测词表概率分布"""

    def __init__(self, vocab_size: int, d_model: int):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model, eps=1e-12),
            nn.Linear(d_model, vocab_size),
        )

    def forward(
        self, encoded_x: torch.Tensor, pred_positions: torch.Tensor
    ) -> torch.Tensor:
        # encoded_x: (B, L, d_model), pred_positions: (B, num_preds)
        batch_size = encoded_x.size(0)
        # 二维高级索引广播：(B, 1) 与 (B, num_preds) 配对抽出目标位置特征 -> (B, num_preds, d_model)
        batch_idx = torch.arange(batch_size, device=encoded_x.device).unsqueeze(1)
        masked_x = encoded_x[batch_idx, pred_positions]
        return self.mlp(masked_x)  # (B, num_preds, vocab_size)


class BERTForPreTraining(nn.Module):
    """
    阶段一：BERT 自监督预训练模型。
    结构 = [共享主干: encoder + pooler] + [预训练专属头: mlm_head + nsp_head]
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 64,
        num_heads: int = 4,
        ffn_hidden: int = 256,
        num_layers: int = 2,
        max_len: int = 64,
        dropout: float = 0.1,
        pad_idx: int = 0,
    ):
        super().__init__()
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
        self.pooler = BertPooler(d_model)
        self.mlm_head = MaskLMHead(vocab_size, d_model)
        self.nsp_head = nn.Linear(d_model, 2)  # 0=非下一句, 1=是下一句
        self.apply(init_bert_weights)

    def forward(
        self,
        tokens: torch.Tensor,
        segments: torch.Tensor,
        pred_positions: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        encoded_x = self.encoder(tokens, segments)       # (B, L, d_model)
        pooled_x = self.pooler(encoded_x)                # (B, d_model)
        mlm_logits = self.mlm_head(encoded_x, pred_positions)  # (B, num_preds, vocab_size)
        nsp_logits = self.nsp_head(pooled_x)             # (B, 2)
        return encoded_x, mlm_logits, nsp_logits

    def save_backbone(self, path: str) -> None:
        """
        只保存「共享主干」权重（encoder + pooler），丢弃预训练专用的 mlm_head 和 nsp_head。
        这就是预训练产物交给下游任务微调的标准形态。
        """
        torch.save(
            {
                "encoder": self.encoder.state_dict(),
                "pooler": self.pooler.state_dict(),
            },
            path,
        )


# =====================================================================
# 4. 阶段二专用：BERT 下游序列分类微调模型（共享主干 + 新分类头）
# =====================================================================
class BERTForSequenceClassification(nn.Module):
    """
    阶段二：BERT 下游句级分类微调模型（本样例用于影评情感二分类：负面=0 / 正面=1）。
    结构 = [加载预训练权重的共享主干: encoder + pooler] + [从零初始化的新分类头: dropout + classifier]

    注意：微调时不再需要 MaskLMHead 和 nsp_head，输入也不再需要 <mask> 词元。
    """

    def __init__(
        self,
        vocab_size: int,
        num_classes: int = 2,
        d_model: int = 64,
        num_heads: int = 4,
        ffn_hidden: int = 256,
        num_layers: int = 2,
        max_len: int = 64,
        dropout: float = 0.1,
        pad_idx: int = 0,
    ):
        super().__init__()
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
        self.pooler = BertPooler(d_model)
        self.dropout = nn.Dropout(dropout)
        # 下游任务专属分类头：从零初始化，微调时与主干一起端到端更新
        self.classifier = nn.Linear(d_model, num_classes)
        self.apply(init_bert_weights)

    def load_pretrained_backbone(self, path: str, map_location=None) -> None:
        """加载阶段一预训练保存的 encoder 和 pooler 权重；classifier 保持随机初始化"""
        ckpt = torch.load(path, map_location=map_location, weights_only=True)
        self.encoder.load_state_dict(ckpt["encoder"])
        self.pooler.load_state_dict(ckpt["pooler"])

    def forward(self, tokens: torch.Tensor, segments: torch.Tensor) -> torch.Tensor:
        # 1. 提取所有词元的双向上下文表示: (B, L, d_model)
        encoded_x = self.encoder(tokens, segments)
        # 2. 通过 Pooler 提取 <cls> 的整句语义向量: (B, d_model)
        pooled_x = self.pooler(encoded_x)
        # 3. 送入新接的下游分类头: (B, num_classes)
        return self.classifier(self.dropout(pooled_x))
