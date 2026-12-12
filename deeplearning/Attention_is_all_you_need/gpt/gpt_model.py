"""
GPT 核心模型模块（经典 GPT-2 Decoder-only 架构 + KV Cache 增量推理 + LoRA 低秩适配）。

设计思路（对比同系列 bert/bert_model.py）：
1. 词表与对话格式：
   - GPTVocab             : 固定 6 个特殊词元 ["<pad>", "<unk>", "<bos>", "<eos>", "<user>", "<assistant>"]（索引 0~5）
   - build_sft_sequence   : 将指令微调 (prompt, answer) 拼成 [<bos>, <user>, ...prompt..., <assistant>, ...answer..., <eos>]
2. 经典 GPT-2 Decoder-only 主干（相比 BERT 的 4 处核心变化）：
   - CausalSelfAttention  : 去掉 Cross-Attention，只保留带「上三角因果掩码」的 Masked Self-Attention，并完整支持 KV Cache
   - PositionWiseFFN      : 逐位置前馈网络（Linear -> GELU -> Linear，隐藏维默认 4 * d_model）
   - GPTBlock             : Pre-LN 残差结构（先 LayerNorm 再进注意力/FFN，残差主干更平滑；BERT 为 Post-LN）
   - GPTModel             : Token Embedding + 可学习位置嵌入 + N 层 GPTBlock + 最终 ln_f + 无偏置 lm_head（Weight Tying 权重共享）
                            与 BERT “预训练后丢弃 MLM/NSP 头、下游换新分类头” 不同，GPT 两阶段共用完整模型（含 lm_head）！
3. 参数高效微调（LoRA）：
   - LoRALinear           : 冻结原权重 W_0 + 低秩旁路 (alpha/r) * (B @ A) + 无损权重合并 merge_to_linear
   - inject_lora_to_gpt   : 冻结整个 GPTModel（含 Embedding 与 lm_head），仅向每层 self_attn 的 W_q / W_v 注入 LoRA
   - merge_lora_in_gpt    : 推理部署前将所有 LoRALinear 合并回普通 nn.Linear，实现零额外开销
   - count_parameters     : 统计 (可训练参数量, 总参数量)
"""

import collections
import math
from typing import Dict, List, Optional, Tuple, Union

import torch
from torch import nn


# =====================================================================
# 1. 词表与 GPT 指令微调序列构造工具
# =====================================================================
class GPTVocab:
    """简易词表：实现词元（token）与整数 ID 的双向映射"""

    # GPT 预训练与指令微调必备的 6 个特殊词元，固定占据索引 0~5
    SPECIAL_TOKENS = ["<pad>", "<unk>", "<bos>", "<eos>", "<user>", "<assistant>"]

    def __init__(self, tokenized_lines: List[List[str]], min_freq: int = 1):
        counter = collections.Counter(
            tok for line in tokenized_lines for tok in line
        )
        self.idx_to_token: List[str] = list(self.SPECIAL_TOKENS)
        self.token_to_idx: Dict[str, int] = {
            tok: idx for idx, tok in enumerate(self.idx_to_token)
        }

        # 按词频降序、字典序升序加入普通词元，确保多次运行词表索引完全确定
        for tok, freq in sorted(counter.items(), key=lambda x: (-x[1], x[0])):
            if freq < min_freq:
                continue
            if tok not in self.token_to_idx:
                self.idx_to_token.append(tok)
                self.token_to_idx[tok] = len(self.idx_to_token) - 1

    def __len__(self) -> int:
        return len(self.idx_to_token)

    def __getitem__(self, tokens: Union[str, List[str]]):
        if isinstance(tokens, str):
            return self.token_to_idx.get(tokens, self.unk_idx)
        return [self[t] for t in tokens]

    def to_tokens(self, indices: Union[int, List[int]]):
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
    def bos_idx(self) -> int:
        return 2

    @property
    def eos_idx(self) -> int:
        return 3

    @property
    def user_idx(self) -> int:
        return 4

    @property
    def assistant_idx(self) -> int:
        return 5


def build_sft_prompt(prompt_tokens: List[str]) -> List[str]:
    """构造推理/测试阶段的指令前缀: [<bos>, <user>, ...prompt..., <assistant>]"""
    return ["<bos>", "<user>"] + list(prompt_tokens) + ["<assistant>"]


def build_sft_sequence(
    prompt_tokens: List[str], answer_tokens: List[str]
) -> List[str]:
    """
    构造阶段二指令微调（SFT）的完整训练序列：
        [<bos>, <user>, ...prompt..., <assistant>, ...answer..., <eos>]
    注意：GPT 不像 BERT 需要 segment_embedding，而是直接用角色特殊词元界定对话边界。
    """
    return build_sft_prompt(prompt_tokens) + list(answer_tokens) + ["<eos>"]


# =====================================================================
# 2. 经典 GPT-2 Decoder-only 模块（Causal Attention + KV Cache + Pre-LN）
# =====================================================================
class CausalSelfAttention(nn.Module):
    """
    带因果掩码（Causal Mask）与 KV Cache 增量缓存的多头自注意力。

    与 BERT 的 MultiHeadSelfAttention 对比：
    - BERT 是双向注意力，每个词元能看到左右全部非 <pad> 词元；
    - GPT 是 Decoder-only 自回归模型，既没有 Encoder-Decoder Cross-Attention，
      也必须用「上三角因果掩码」严禁位置 i 看到未来的位置 j > i；
    - 正因为因果掩码保证历史位置 k_t, v_t 只依赖 <= t 的输入，在自回归推理时
      可以把历史 Key/Value 缓存下来（KV Cache），每步只喂入 1 个新词元。
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        max_len: int = 128,
        dropout: float = 0.1,
    ):
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(f"d_model ({d_model}) 必须能被 num_heads ({num_heads}) 整除")

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_head = d_model // num_heads
        self.max_len = max_len

        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
        self.attn_dropout = nn.Dropout(dropout)

        # 预先注册上三角布尔掩码（不含主对角线）：causal_mask[i, j] == True 表示 j > i（未来位置，需屏蔽）
        # 使用 register_buffer 注册，随模型 .to(device) 自动迁移，但不作为可训练参数更新
        causal_mask = torch.triu(
            torch.ones(max_len, max_len, dtype=torch.bool), diagonal=1
        )
        self.register_buffer("causal_mask", causal_mask)

    def forward(
        self,
        x: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
        past_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        参数:
            x               : (B, L_q, d_model)
                              - 训练 / Prefill 阶段: L_q = 序列长度 L
                              - KV Cache Decode 单步: L_q = 1
            key_padding_mask: 可选 (B, L_total)，True 表示该 Key 位置为 <pad>
            past_kv         : 可选 (past_k, past_v)，每个形状为 (B, H, L_past, d_head)
        返回:
            out             : (B, L_q, d_model)
            present_kv      : (k, v)，每个形状为 (B, H, L_past + L_q, d_head)
        """
        B, L_q, _ = x.shape

        # 1. 线性投影并拆成多头: (B, L_q, d_model) -> (B, H, L_q, d_head)
        q = self.W_q(x).view(B, L_q, self.num_heads, self.d_head).transpose(1, 2)
        k = self.W_k(x).view(B, L_q, self.num_heads, self.d_head).transpose(1, 2)
        v = self.W_v(x).view(B, L_q, self.num_heads, self.d_head).transpose(1, 2)

        # 2. 若存在 KV Cache，沿序列维 dim=2 拼接历史 K/V:
        #    (B, H, L_past, d_head) + (B, H, L_q, d_head) -> (B, H, L_total, d_head)
        if past_kv is not None:
            past_k, past_v = past_kv
            k = torch.cat([past_k, k], dim=2)
            v = torch.cat([past_v, v], dim=2)

        present_kv = (k, v)
        L_total = k.size(2)
        L_past = L_total - L_q

        if L_total > self.max_len:
            raise ValueError(f"总序列长度 {L_total} 超过最大上下文长度 {self.max_len}")

        # 3. 缩放点积注意力分数: (B, H, L_q, d_head) @ (B, H, d_head, L_total) -> (B, H, L_q, L_total)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head)

        # 4. 施加因果掩码：
        #    - 当 L_q > 1（训练、Prefill 或带偏移的多步追加）时，第 i 个查询的绝对位置是 L_past + i，
        #      需从缓冲矩阵切出 [L_past : L_total, : L_total]，屏蔽所有 j > L_past + i 的未来位置；
        #    - 当 L_q == 1（Decode 单步生成）时，当前新词元位于最右侧绝对位置 L_past，
        #      它合法可见所有 0..L_past 的历史与自身 Key，不存在“未来列”，无需额外掩码。
        if L_q > 1:
            mask_slice = self.causal_mask[L_past:L_total, :L_total]  # (L_q, L_total)
            scores = scores.masked_fill(mask_slice[None, None, :, :], float("-inf"))

        # 5. 可选屏蔽 <pad> 键列: (B, L_total) -> (B, 1, 1, L_total)
        if key_padding_mask is not None:
            scores = scores.masked_fill(key_padding_mask[:, None, None, :], float("-inf"))

        # 6. Softmax 归一化并加权汇总 Value: (B, H, L_q, L_total) @ (B, H, L_total, d_head) -> (B, H, L_q, d_head)
        attn_weights = self.attn_dropout(torch.softmax(scores, dim=-1))
        context = torch.matmul(attn_weights, v)

        # 7. 拼回多头并做输出投影: (B, H, L_q, d_head) -> (B, L_q, d_model)
        context = context.transpose(1, 2).contiguous().view(B, L_q, self.d_model)
        out = self.W_o(context)
        return out, present_kv


class PositionWiseFFN(nn.Module):
    """逐位置前馈网络（与 BERT 一致使用 GELU，经典 GPT-2 中 ffn_hidden = 4 * d_model）"""

    def __init__(self, d_model: int, ffn_hidden: int):
        super().__init__()
        self.dense1 = nn.Linear(d_model, ffn_hidden)
        self.act = nn.GELU()
        self.dense2 = nn.Linear(ffn_hidden, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # (B, L, d_model) -> (B, L, ffn_hidden) -> (B, L, d_model)
        return self.dense2(self.act(self.dense1(x)))


class GPTBlock(nn.Module):
    """
    单个经典 GPT-2 解码器块（Pre-LN 残差架构）：
        x = x + Dropout(CausalSelfAttention(LN1(x)))
        x = x + Dropout(FFN(LN2(x)))

    与 BERT 的 Post-LN（x = LN(x + SubLayer(x))）对比：
    Pre-LN 保留了一条畅通无阻的恒等残差通路，反向传播时梯度可以直接跨层回传，
    大幅缓解深层语言模型的梯度消失与训练不稳定问题（缺点是所有块结束后需额外补一层 ln_f）。
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        ffn_hidden: int,
        max_len: int = 128,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model, eps=1e-5)
        self.self_attn = CausalSelfAttention(
            d_model=d_model, num_heads=num_heads, max_len=max_len, dropout=dropout
        )
        self.dropout1 = nn.Dropout(dropout)

        self.ln2 = nn.LayerNorm(d_model, eps=1e-5)
        self.ffn = PositionWiseFFN(d_model, ffn_hidden)
        self.dropout2 = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
        past_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        # 子层 1：Pre-LN 因果多头自注意力 + 残差连接
        attn_out, present_kv = self.self_attn(
            self.ln1(x), key_padding_mask=key_padding_mask, past_kv=past_kv
        )
        x = x + self.dropout1(attn_out)

        # 子层 2：Pre-LN 前馈网络 + 残差连接
        x = x + self.dropout2(self.ffn(self.ln2(x)))
        return x, present_kv


def init_gpt_weights(module: nn.Module) -> None:
    """经典 GPT-2 风格初始化：Linear 与 Embedding 使用 N(0, 0.02)，LayerNorm 用 1/0"""
    if isinstance(module, nn.Linear):
        nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.Embedding):
        nn.init.normal_(module.weight, mean=0.0, std=0.02)
    elif isinstance(module, nn.LayerNorm):
        nn.init.ones_(module.weight)
        nn.init.zeros_(module.bias)


class GPTModel(nn.Module):
    """
    完整经典 GPT-2 语言模型（同时用于阶段一 CLM 预训练、阶段二 SFT 指令微调与自回归推理）。

    结构流向：
        tokens (B, L_q)
          -> token_embedding + pos_embedding(past_len .. past_len + L_q - 1) -> Dropout
          -> N x GPTBlock (Pre-LN + CausalSelfAttention + FFN)
          -> ln_f (Pre-LN 架构必需的最终归一化层)
          -> lm_head (无偏置线性层，与 token_embedding 共享权重 Weight Tying)
          -> logits (B, L_q, vocab_size)

    与 BERT 两阶段范式的本质区别：
    BERT 预训练后丢弃 mlm_head/nsp_head，微调时新接随机初始化的 classifier；
    GPT 把所有下游任务统一转化为“给定前缀续写下一个词元”，预训练与 SFT 使用完全相同的模型结构
    与全套权重（含 lm_head），实现零结构改动无缝迁移。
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
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.num_heads = num_heads
        self.ffn_hidden = ffn_hidden
        self.num_layers = num_layers
        self.max_len = max_len
        self.pad_idx = pad_idx

        # 嵌入层：注意 GPT 不需要 BERT 的 segment_embedding，也不在 Embedding 后加 LayerNorm
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.pos_embedding = nn.Embedding(max_len, d_model)
        self.emb_dropout = nn.Dropout(dropout)

        # N 层 Pre-LN 解码器块
        self.blocks = nn.ModuleList(
            [
                GPTBlock(
                    d_model=d_model,
                    num_heads=num_heads,
                    ffn_hidden=ffn_hidden,
                    max_len=max_len,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )

        # Pre-LN 架构必须在输出头前补一层最终 LayerNorm
        self.ln_f = nn.LayerNorm(d_model, eps=1e-5)

        # 语言模型输出头（bias=False），与 token_embedding 共享权重（Weight Tying）
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

        # 先执行 GPT-2 N(0, 0.02) 权重初始化，再绑定输入/输出嵌入矩阵为同一份 Parameter
        self.apply(init_gpt_weights)
        self.lm_head.weight = self.token_embedding.weight

    def forward(
        self,
        tokens: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
        past_kvs: Optional[Tuple[Tuple[torch.Tensor, torch.Tensor], ...]] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Tuple[Tuple[torch.Tensor, torch.Tensor], ...]]]:
        """
        前向传播。

        参数:
            tokens          : (B, L_q) 整数词元 ID
            key_padding_mask: 可选 (B, L_total)，True 表示 <pad>；
                              当 past_kvs 为 None 且未显式传入时，自动按 tokens == pad_idx 构造
            past_kvs        : 可选，长度为 num_layers 的元组，每层为 (past_k, past_v)
            use_cache       : 是否返回本步更新后的 present_kvs 供下一步增量解码使用
        返回:
            logits          : (B, L_q, vocab_size)
            present_kvs     : 若 use_cache=True 返回每层更新后的 KV 元组，否则返回 None
        """
        past_len = 0 if past_kvs is None else past_kvs[0][0].size(2)
        seq_len = tokens.size(1)
        if past_len + seq_len > self.max_len:
            raise ValueError(
                f"位置范围 [{past_len}, {past_len + seq_len}) 超过最大上下文长度 {self.max_len}"
            )

        if key_padding_mask is None and past_kvs is None:
            key_padding_mask = tokens == self.pad_idx

        # 关键细节：带 KV Cache 解码时，新词元的绝对位置必须是 past_len .. past_len + seq_len - 1
        positions = torch.arange(
            past_len, past_len + seq_len, dtype=torch.long, device=tokens.device
        ).unsqueeze(0)  # (1, L_q)

        # (B, L_q, d_model) + (1, L_q, d_model) 广播相加
        x = self.emb_dropout(self.token_embedding(tokens) + self.pos_embedding(positions))

        present_kvs = [] if use_cache else None
        for idx, block in enumerate(self.blocks):
            layer_past = None if past_kvs is None else past_kvs[idx]
            x, present_kv = block(
                x, key_padding_mask=key_padding_mask, past_kv=layer_past
            )
            if use_cache:
                assert present_kvs is not None
                present_kvs.append(present_kv)

        x = self.ln_f(x)            # (B, L_q, d_model)
        logits = self.lm_head(x)    # (B, L_q, vocab_size)
        return logits, (tuple(present_kvs) if use_cache else None)

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int,
        eos_idx: int,
        temperature: float = 0.0,
        use_cache: bool = True,
        return_step_logits: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, List[torch.Tensor]]]:
        """
        自回归文本生成（建议在 model.eval() 下调用以关闭 Dropout）。

        参数:
            input_ids         : (B, L_prompt) 起始提示词元 ID
            max_new_tokens    : 最多新生成的词元数量
            eos_idx           : 终止词元 <eos> 的 ID，当 batch 内所有样本都生成 <eos> 时提前停止
            temperature       : <= 0 使用贪心解码 (argmax)；> 0 按温度缩放后多项式采样
            use_cache         : True 启用 Prefill + KV Cache 单步 Decode；
                                False 每步重新送入完整历史序列（用于对照验证数值等价性）
            return_step_logits: 若为 True，额外返回每一步用于选词的 (B, vocab_size) logits 列表
        """
        generated = input_ids.clone()
        batch_size = generated.size(0)
        finished = torch.zeros(batch_size, dtype=torch.bool, device=generated.device)
        step_logits_list: List[torch.Tensor] = []

        past_kvs = None
        next_input = generated

        for _ in range(max_new_tokens):
            if use_cache:
                # 第 0 步 Prefill 送入完整 prompt (B, L_prompt)；后续 Decode 仅送入上一步新词元 (B, 1)
                past_len = 0 if past_kvs is None else past_kvs[0][0].size(2)
                if past_len + next_input.size(1) > self.max_len:
                    break
                logits, past_kvs = self.forward(
                    next_input, past_kvs=past_kvs, use_cache=True
                )
            else:
                # 无缓存模式：每步将迄今为止的全部词元 (B, L_cur) 重新前向计算一遍
                if generated.size(1) > self.max_len:
                    break
                logits, _ = self.forward(generated, past_kvs=None, use_cache=False)

            # 取最后一个时间步的词表打分: (B, vocab_size)
            next_token_logits = logits[:, -1, :]
            if return_step_logits:
                step_logits_list.append(next_token_logits.clone())

            if temperature <= 0.0:
                next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)  # (B, 1)
            else:
                probs = torch.softmax(next_token_logits / temperature, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)  # (B, 1)

            # 已提前结束的样本后续补 <eos> 保持对齐
            next_token = torch.where(
                finished.unsqueeze(1),
                torch.full_like(next_token, eos_idx),
                next_token,
            )
            generated = torch.cat([generated, next_token], dim=1)
            finished = finished | (next_token.squeeze(1) == eos_idx)

            if use_cache:
                next_input = next_token

            if finished.all():
                break

        if return_step_logits:
            return generated, step_logits_list
        return generated

    def save_checkpoint(self, path: str) -> None:
        """
        保存完整 GPT 模型权重（包含嵌入层、所有 GPTBlock、ln_f 以及 lm_head）。
        对比 BERTForPreTraining.save_backbone() 只保存主干而丢弃 mlm_head/nsp_head，
        GPT 在 SFT 阶段直接复用同一个 lm_head，因此完整保存整套 state_dict。
        """
        torch.save(self.state_dict(), path)

    def load_checkpoint(self, path: str, map_location=None) -> None:
        """加载完整的预训练或微调权重快照（保持 token_embedding 与 lm_head 的权重共享关系）"""
        state_dict = torch.load(path, map_location=map_location, weights_only=True)
        self.load_state_dict(state_dict)
        # 显式确保 Weight Tying 引用关系保持不变
        self.lm_head.weight = self.token_embedding.weight


# =====================================================================
# 3. 手写 LoRA（低秩适配）模块与 GPT 注入 / 无损合并工具
# =====================================================================
class LoRALinear(nn.Module):
    """
    对一个已有的 nn.Linear 层套上低秩旁路：
        y = W_0 x + b + (alpha / r) * (B @ A) x

    形状对照（设输入维度 d_in，输出维度 d_out，秩 r << min(d_in, d_out)）：
    - base_layer.weight : (d_out, d_in)  [冻结，requires_grad=False]
    - lora_A            : (r, d_in)      [可训练，Kaiming 均匀初始化，降维到 r]
    - lora_B            : (d_out, r)     [可训练，严格全 0 初始化，升维回 d_out]
    - B @ A             : (d_out, d_in)  [与 W_0 形状完全一致，推理前可无损合并]
    """

    def __init__(
        self,
        base_layer: nn.Linear,
        r: int = 4,
        alpha: float = 8.0,
        dropout: float = 0.0,
    ):
        super().__init__()
        if r <= 0:
            raise ValueError("LoRA 的秩 r 必须为正整数")

        self.base_layer = base_layer
        self.in_features = base_layer.in_features
        self.out_features = base_layer.out_features
        self.r = r
        self.alpha = alpha
        self.scaling = alpha / r

        device = base_layer.weight.device
        dtype = base_layer.weight.dtype

        # 1. 冻结原预训练权重与偏置
        self.base_layer.weight.requires_grad = False
        if self.base_layer.bias is not None:
            self.base_layer.bias.requires_grad = False

        # 2. 定义低秩可训练矩阵 A 和 B（创建在与原权重相同的 device/dtype 上）
        self.lora_A = nn.Parameter(torch.empty(r, self.in_features, device=device, dtype=dtype))
        self.lora_B = nn.Parameter(torch.zeros(self.out_features, r, device=device, dtype=dtype))
        self.lora_dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        # 3. 经典初始化：A 用 Kaiming 均匀分布，B 严格全 0，保证第 0 步增量 B @ A == 0
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 冻结主干计算: (..., d_in) -> (..., d_out)
        base_out = self.base_layer(x)

        # 低秩旁路计算（先降维到 r 再升维，避免显式构造 d_out x d_in 大矩阵）:
        # (..., d_in) @ (d_in, r) -> (..., r) @ (r, d_out) -> (..., d_out)
        lora_x = self.lora_dropout(x)
        lora_out = (lora_x @ self.lora_A.T) @ self.lora_B.T * self.scaling
        return base_out + lora_out

    @torch.no_grad()
    def merge_to_linear(self) -> nn.Linear:
        """
        将低秩旁路无损合并回原线性层：W_merged = W_0 + (alpha / r) * (B @ A)。
        合并后退化为普通 nn.Linear，部署推理零额外计算量与显存开销。
        """
        merged = nn.Linear(
            self.in_features,
            self.out_features,
            bias=self.base_layer.bias is not None,
            device=self.base_layer.weight.device,
            dtype=self.base_layer.weight.dtype,
        )
        delta_w = (self.lora_B @ self.lora_A) * self.scaling  # (d_out, d_in)
        merged.weight.copy_(self.base_layer.weight + delta_w)
        if self.base_layer.bias is not None:
            merged.bias.copy_(self.base_layer.bias)
        return merged


def inject_lora_to_gpt(
    model: GPTModel,
    r: int = 4,
    alpha: float = 8.0,
    lora_dropout: float = 0.05,
) -> None:
    """
    将 LoRA 注入整个 GPTModel：
    1. 冻结 GPTModel 全部原始参数（包括 token_embedding、pos_embedding、ln_f 和共享的 lm_head）；
       注意对比 BERT LoRA：GPT 没有新接分类头，因此连输出头也不需要单独解冻！
    2. 把每一层 GPTBlock 中 self_attn 的 W_q 与 W_v 替换为 LoRALinear。
    """
    for p in model.parameters():
        p.requires_grad = False

    for block in model.blocks:
        block.self_attn.W_q = LoRALinear(
            block.self_attn.W_q, r=r, alpha=alpha, dropout=lora_dropout
        )
        block.self_attn.W_v = LoRALinear(
            block.self_attn.W_v, r=r, alpha=alpha, dropout=lora_dropout
        )


def merge_lora_in_gpt(model: GPTModel) -> None:
    """将 GPTModel 中所有 LoRALinear 合并还原为普通 nn.Linear（用于推理部署）"""
    for block in model.blocks:
        if isinstance(block.self_attn.W_q, LoRALinear):
            block.self_attn.W_q = block.self_attn.W_q.merge_to_linear()
        if isinstance(block.self_attn.W_v, LoRALinear):
            block.self_attn.W_v = block.self_attn.W_v.merge_to_linear()


def count_parameters(model: nn.Module) -> Tuple[int, int]:
    """
    返回 (可训练参数量, 总参数量)。
    说明：PyTorch 的 model.parameters() 会自动去重共享权重（如 Weight Tying 的
    token_embedding.weight 与 lm_head.weight），因此不会重复统计。
    """
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return trainable, total
