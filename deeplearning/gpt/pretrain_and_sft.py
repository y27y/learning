"""
GPT 两阶段完整样例：
  阶段一「自监督因果语言模型预训练（CLM Pre-training）」
  -> 阶段二「指令微调（Instruction SFT：全量 SFT vs LoRA SFT）」
  -> 严格数值校验（KV Cache 等价性 + LoRA 无损合并等价性）

【教学设计与对比（衔接同系列 bert/ 目录）】
1. 统一领域语料（短影评场景）：
   - 阶段一（CLM 预训练）：仅提供「无标签」的自然影评段落（无 <user>/<assistant>、无情感标签），
     通过错位预测下一个词元（x = seq[:, :-1], y = seq[:, 1:]）学会流畅续写与词义聚类
     （如 wonderful/brilliant/lovely 自动聚类到 great/good 附近，terrible/awful/messy 聚类到 bad/poor 附近）。
   - 阶段二（Instruction SFT）：直接加载完整的 gpt_pretrained.pt（含 lm_head，不换头！），
     用极少量带格式指令样本 [<bos>, <user>, ...prompt..., <assistant>, ...answer..., <eos>] 微调，
     并严格实现「Prompt 损失屏蔽（Prompt Loss Masking）」：将 <bos> 直到 <assistant> 的标签全设为 -100，
     使 CrossEntropyLoss(ignore_index=-100) 只在助手回答 + <eos> 上计算损失。
   - 泛化测试集：全部使用 SFT 训练集里【从未出现过】的评价词（仅在阶段一无标签预训练中见过），
     直观对比：
       (a) 仅预训练基座（Pretrained Base）：只会自由续写，无法按指令格式作答；
       (b) 全量 SFT（Full SFT）：高准确率按格式作答，但更新 100% 参数；
       (c) LoRA SFT（r=4, alpha=8.0）：冻结 100% 原始权重（W_q 变化量 0.0000），
           仅训练不到 2% 的低秩旁路参数即可达到同等指令泛化准确率！
2. 两个严格数值断言（assert）：
   - KV Cache 校验：use_cache=True vs use_cache=False 生成 token ID 完全一致，且逐步 logits 最大绝对误差 < 1e-5；
   - LoRA 合并校验：merge_lora_in_gpt 前后 logits 最大绝对误差 < 1e-5，且参数量还原为原始 GPTModel。

运行方式：
    python Attention_is_all_you_need/gpt/pretrain_and_sft.py
"""

import math
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from gpt_model import (
    GPTModel,
    GPTVocab,
    build_sft_prompt,
    build_sft_sequence,
    count_parameters,
    inject_lora_to_gpt,
    merge_lora_in_gpt,
)


# =====================================================================
# 0. 构造统一领域的演示语料（无标签段落用于阶段一；少量指令对用于阶段二）
# =====================================================================
def build_unlabeled_passages(seed: int = 42) -> List[str]:
    """
    构造一批「无标签」自然短影评段落用于阶段一 CLM 自监督预训练。

    关键设计：
    - 预训练语料中完全不包含 <user>/<assistant> 或任何情感问答标签；
    - 但正面评价词（seen: great/good/fun/nice/happy/love；unseen: wonderful/brilliant/warm/sweet/lovely/enjoy/praise）
      总是在同一语境中共同出现并续写出正面行为；
    - 负面评价词（seen: bad/poor/boring/weak/tired/hate；unseen: terrible/awful/dull/slow/noisy/messy/dislike/regret）
      总是在同一语境中共同出现并续写出负面行为；
    - 仅靠“预测下一个词”，GPT 就会在隐空间自动把同极性词汇聚在一起，为阶段二少样本 SFT 迁移打底。
    """
    rng = random.Random(seed)
    pos_adj = [
        "great", "good", "fun", "nice", "happy",
        "wonderful", "brilliant", "warm", "sweet", "lovely",
    ]
    pos_verb = ["love", "enjoy", "praise"]

    neg_adj = [
        "bad", "poor", "boring", "weak", "tired",
        "terrible", "awful", "dull", "slow", "noisy", "messy",
    ]
    neg_verb = ["hate", "dislike", "regret"]

    nouns = ["movie", "film", "story", "plot", "acting", "music"]
    subjects = ["we", "i", "everyone"]

    passages: List[str] = []

    # 生成 100 条自然正面影评段落 + 100 条自然负面影评段落（共 200 条，全部无标签）
    # 说明：如同真实大模型在互联网影评上预训练一样，普通英文词（review/sentiment/positive/negative/verdict/recommend/skip）
    # 会以自然叙述句形式出现，但阶段一语料中完全不含 <user>/<assistant> 与指令问答格式。
    for idx in range(100):
        a1, a2, a3, a4 = rng.sample(pos_adj, 4)
        n1, n2 = rng.sample(nouns, 2)
        v1 = pos_verb[idx % len(pos_verb)]
        s1 = rng.choice(subjects)
        pattern = idx % 4
        if pattern == 0:
            text = f"the {n1} is {a1} and {a2} . {s1} {v1} this {a3} {n2} ."
        elif pattern == 1:
            text = f"the {n1} feels {a1} and {a2} . this review shows positive sentiment , we recommend it ."
        elif pattern == 2:
            text = f"{s1} {v1} this {a1} {n1} . the {n2} is {a2} , our verdict is positive ."
        else:
            text = f"the {n1} feels {a1} and {a2} . the {n2} is {a3} and {a4} ."
        passages.append(text)

    for idx in range(100):
        a1, a2, a3, a4 = rng.sample(neg_adj, 4)
        n1, n2 = rng.sample(nouns, 2)
        v1 = neg_verb[idx % len(neg_verb)]
        s1 = rng.choice(subjects)
        pattern = idx % 4
        if pattern == 0:
            text = f"the {n1} is {a1} and {a2} . {s1} {v1} this {a3} {n2} ."
        elif pattern == 1:
            text = f"the {n1} feels {a1} and {a2} . this review shows negative sentiment , we skip it ."
        elif pattern == 2:
            text = f"{s1} {v1} this {a1} {n1} . the {n2} is {a2} , our verdict is negative ."
        else:
            text = f"the {n1} feels {a1} and {a2} . the {n2} is {a3} and {a4} ."
        passages.append(text)

    rng.shuffle(passages)
    return passages


UNLABELED_PASSAGES: List[str] = build_unlabeled_passages(seed=42)

POS_ANSWER = "sentiment is positive , verdict is recommend"
NEG_ANSWER = "sentiment is negative , verdict is skip"

# 阶段二：指令微调训练集（共 16 条，仅覆盖基础评价词：great/good/fun/nice/happy/love vs bad/poor/boring/weak/tired/hate）
SFT_TRAIN: List[Tuple[str, str]] = [
    ("review : the movie is great and fun . sentiment ?", POS_ANSWER),
    ("review : the acting feels good and nice . sentiment ?", POS_ANSWER),
    ("review : the story is good and happy . sentiment ?", POS_ANSWER),
    ("review : the plot feels fun and great . sentiment ?", POS_ANSWER),
    ("review : the music is nice and happy . sentiment ?", POS_ANSWER),
    ("review : we love this great film . sentiment ?", POS_ANSWER),
    ("review : i love this good movie . sentiment ?", POS_ANSWER),
    ("review : everyone love this nice story . sentiment ?", POS_ANSWER),
    ("review : the movie is bad and boring . sentiment ?", NEG_ANSWER),
    ("review : the acting feels poor and weak . sentiment ?", NEG_ANSWER),
    ("review : the story is poor and boring . sentiment ?", NEG_ANSWER),
    ("review : the plot feels weak and tired . sentiment ?", NEG_ANSWER),
    ("review : the music is bad and tired . sentiment ?", NEG_ANSWER),
    ("review : we hate this bad film . sentiment ?", NEG_ANSWER),
    ("review : i hate this poor movie . sentiment ?", NEG_ANSWER),
    ("review : everyone hate this boring story . sentiment ?", NEG_ANSWER),
]

# 阶段二：未见指令测试集（共 12 条，正负完全对称）
# 注意：所有核心评价词（wonderful/brilliant/warm/sweet/lovely/enjoy/praise vs
# terrible/awful/dull/slow/noisy/messy/dislike/regret）在 SFT_TRAIN 中【从未出现过】，
# 仅在阶段一无标签 CLM 预训练语料中出现过，专门用来验证预训练语义能否迁移到指令遵循任务！
SFT_TEST: List[Tuple[str, str]] = [
    ("review : the film is wonderful and lovely . sentiment ?", POS_ANSWER),
    ("review : the story is brilliant and warm . sentiment ?", POS_ANSWER),
    ("review : the music feels sweet and lovely . sentiment ?", POS_ANSWER),
    ("review : the plot feels warm and brilliant . sentiment ?", POS_ANSWER),
    ("review : we enjoy this wonderful movie . sentiment ?", POS_ANSWER),
    ("review : everyone praise this sweet film . sentiment ?", POS_ANSWER),
    ("review : the film is terrible and messy . sentiment ?", NEG_ANSWER),
    ("review : the story is awful and dull . sentiment ?", NEG_ANSWER),
    ("review : the music feels noisy and slow . sentiment ?", NEG_ANSWER),
    ("review : the plot feels dull and awful . sentiment ?", NEG_ANSWER),
    ("review : we dislike this terrible movie . sentiment ?", NEG_ANSWER),
    ("review : everyone regret this messy film . sentiment ?", NEG_ANSWER),
]


# =====================================================================
# 1. 数据管道：阶段一 CLM 错位数据集 & 阶段二 Prompt Loss Masking 数据集
# =====================================================================
class CLMPretrainDataset(Dataset):
    """
    阶段一自监督因果语言模型（CLM）数据集：
    每条样本构造为 [<bos>, w1, w2, ..., wn, <eos>, <pad>, ...]，
    按标准自回归错位切片：
      x = seq[:-1]  (模型输入)
      y = seq[1:]   (下一步真实词元；所有 <pad> 位置设为 -100，CrossEntropyLoss 自动忽略)
    """

    def __init__(self, passages: List[str], vocab: GPTVocab, max_seq_len: int = 24):
        self.vocab = vocab
        self.max_seq_len = max_seq_len
        self.samples: List[Tuple[torch.Tensor, torch.Tensor]] = []

        for text in passages:
            tokens = ["<bos>"] + text.split() + ["<eos>"]
            ids = vocab[tokens][:max_seq_len]
            pad_len = max_seq_len - len(ids)
            ids = ids + [vocab.pad_idx] * pad_len

            x = ids[:-1]
            y = [tok_id if tok_id != vocab.pad_idx else -100 for tok_id in ids[1:]]
            self.samples.append(
                (torch.tensor(x, dtype=torch.long), torch.tensor(y, dtype=torch.long))
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.samples[idx]


class SFTDataset(Dataset):
    """
    阶段二指令微调（SFT）数据集，严格实现 Prompt Loss Masking：
      完整序列 seq = [<bos>, <user>, ...prompt..., <assistant>, ...answer..., <eos>, <pad>...]
      未错位标签 labels_full：
        - 索引 0 .. assistant_pos（涵盖 <bos>、<user>、全部 prompt 以及 <assistant>）全部填 -100；
        - 仅保留 assistant 回答词元与 <eos> 的真实词元 ID；
        - 所有 <pad> 位置也填 -100。
      错位切片后：
        x = seq[:-1]
        y = labels_full[1:]
      对齐效果：输入位置为 <assistant> 时，对应的目标 y 正好是 answer 的第 1 个词元；
      此前所有 prompt 位置的 y 均为 -100，反向传播不计算任何 prompt 损失！
    """

    def __init__(
        self,
        pairs: List[Tuple[str, str]],
        vocab: GPTVocab,
        max_seq_len: int = 32,
    ):
        self.vocab = vocab
        self.max_seq_len = max_seq_len
        self.samples: List[Tuple[torch.Tensor, torch.Tensor]] = []

        for prompt_text, answer_text in pairs:
            full_tokens = build_sft_sequence(prompt_text.split(), answer_text.split())
            if len(full_tokens) > max_seq_len:
                raise ValueError(
                    f"SFT 样本长度 {len(full_tokens)} 超过 max_seq_len={max_seq_len}"
                )

            assistant_pos = full_tokens.index("<assistant>")
            seq_ids = vocab[full_tokens]
            pad_len = max_seq_len - len(seq_ids)
            seq_ids = seq_ids + [vocab.pad_idx] * pad_len

            # Prompt Loss Masking：从 0 到 assistant_pos（含 <assistant>）以及所有 <pad> 全置 -100
            labels_full = list(seq_ids)
            for pos in range(assistant_pos + 1):
                labels_full[pos] = -100
            for pos in range(len(full_tokens), max_seq_len):
                labels_full[pos] = -100

            x = seq_ids[:-1]
            y = labels_full[1:]
            self.samples.append(
                (torch.tensor(x, dtype=torch.long), torch.tensor(y, dtype=torch.long))
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.samples[idx]


# =====================================================================
# 2. 文本生成与评估辅助函数
# =====================================================================
@torch.no_grad()
def generate_continuation(
    model: GPTModel,
    prompt_tokens: List[str],
    vocab: GPTVocab,
    device: torch.device,
    max_new_tokens: int = 12,
    use_cache: bool = True,
) -> List[str]:
    """给定起始词元列表，返回新生成的词元列表（截断到 <eos> 为止，不含 <eos>）"""
    model.eval()
    input_ids = torch.tensor([vocab[prompt_tokens]], dtype=torch.long, device=device)
    out_ids = model.generate(
        input_ids=input_ids,
        max_new_tokens=max_new_tokens,
        eos_idx=vocab.eos_idx,
        temperature=0.0,
        use_cache=use_cache,
    )
    new_ids = out_ids[0, len(prompt_tokens) :].tolist()
    if vocab.eos_idx in new_ids:
        new_ids = new_ids[: new_ids.index(vocab.eos_idx)]
    return vocab.to_tokens(new_ids)


@torch.no_grad()
def evaluate_sft(
    model: GPTModel,
    pairs: List[Tuple[str, str]],
    vocab: GPTVocab,
    device: torch.device,
    max_new_tokens: int = 12,
) -> Tuple[float, List[Tuple[str, str, str, bool]]]:
    """
    在指令微调数据集上做严格精确匹配评估（Exact Match）：
    输入 [<bos>, <user>, ...prompt..., <assistant>]，贪心解码到 <eos>，
    生成文本与参考答案完全一致才记为正确。
    """
    model.eval()
    correct = 0
    details: List[Tuple[str, str, str, bool]] = []
    for prompt_text, target_answer in pairs:
        prompt_tokens = build_sft_prompt(prompt_text.split())
        pred_tokens = generate_continuation(
            model, prompt_tokens, vocab, device, max_new_tokens=max_new_tokens, use_cache=True
        )
        pred_text = " ".join(pred_tokens)
        is_ok = pred_text == target_answer
        correct += int(is_ok)
        details.append((prompt_text, target_answer, pred_text, is_ok))
    return correct / len(pairs), details


# =====================================================================
# 3. 阶段一：CLM 自监督预训练
# =====================================================================
def run_clm_pretraining(
    vocab: GPTVocab,
    model_cfg: dict,
    save_path: Path,
    device: torch.device,
    num_epochs: int = 80,
    batch_size: int = 32,
    lr: float = 3e-3,
) -> Tuple[GPTModel, float, float]:
    print("=" * 78)
    print("【阶段一】GPT 自监督因果语言模型预训练（CLM: Next-Token Prediction）")
    print("=" * 78)

    torch.manual_seed(42)
    dataset = CLMPretrainDataset(UNLABELED_PASSAGES, vocab, max_seq_len=24)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    # 展示一条真实错位样本，直观核对 x = seq[:-1] 与 y = seq[1:]
    sx, sy = dataset[0]
    valid_n = (sx != vocab.pad_idx).sum().item()
    print("示例 CLM 预训练样本（截取有效前缀）:")
    print("  输入 x = seq[:-1]:", vocab.to_tokens(sx[:valid_n].tolist()))
    print(
        "  目标 y = seq[1:] :",
        [vocab.to_tokens(t) if t != -100 else "(忽略:-100)" for t in sy[:valid_n].tolist()],
    )
    print()

    model = GPTModel(vocab_size=len(vocab), pad_idx=vocab.pad_idx, **model_cfg).to(device)
    trainable_cnt, total_cnt = count_parameters(model)
    assert model.lm_head.weight is model.token_embedding.weight, "Weight Tying 绑定失败"
    print(
        f"  模型结构: d_model={model_cfg['d_model']}, H={model_cfg['num_heads']}, "
        f"ffn={model_cfg['ffn_hidden']}, L={model_cfg['num_layers']}, max_len={model_cfg['max_len']}"
    )
    print(
        f"  参数量  : {trainable_cnt:,} / {total_cnt:,} "
        f"（已启用 Weight Tying: lm_head.weight 与 token_embedding.weight 共享）\n"
    )

    criterion = nn.CrossEntropyLoss(ignore_index=-100)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    init_loss, init_ppl = 0.0, 0.0
    final_loss, final_ppl = 0.0, 0.0

    for epoch in range(1, num_epochs + 1):
        model.train()
        total_loss = 0.0
        total_tokens = 0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits, _ = model(x)  # (B, L-1, V)
            loss = criterion(logits.reshape(-1, len(vocab)), y.reshape(-1))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            valid_toks = (y != -100).sum().item()
            total_loss += loss.item() * valid_toks
            total_tokens += valid_toks

        avg_loss = total_loss / total_tokens
        ppl = math.exp(avg_loss)
        if epoch == 1:
            init_loss, init_ppl = avg_loss, ppl
        if epoch == num_epochs:
            final_loss, final_ppl = avg_loss, ppl
        if epoch in (1, 15, 30, 50, num_epochs):
            print(f"  Pretrain Epoch {epoch:3d}/{num_epochs} | clm_loss={avg_loss:.4f} | PPL={ppl:6.2f}")

    # 抽检预训练基座的自由续写能力（无指令格式）
    print("\n--- 阶段一预训练基座「自由续写」抽检 ---")
    free_prompts = [
        ["<bos>", "the", "movie", "is", "wonderful", "and"],
        ["<bos>", "the", "story", "feels", "terrible", "and"],
    ]
    for p_toks in free_prompts:
        cont = generate_continuation(model, p_toks, vocab, device, max_new_tokens=10, use_cache=True)
        print(f"  前缀: {' '.join(p_toks[1:])}")
        print(f"    -> 续写: {' '.join(cont)}")

    # 保存完整 GPT 权重（包含 lm_head，与 BERT 只保存 encoder+pooler 形成鲜明对比）
    model.save_checkpoint(str(save_path))
    print(f"\n[权重保存] 已保存完整 GPT 预训练权重（含 lm_head）到: {save_path.name}")
    print(f"           预训练收敛: loss {init_loss:.4f} -> {final_loss:.4f} | PPL {init_ppl:.2f} -> {final_ppl:.2f}\n")
    return model, final_loss, final_ppl


# =====================================================================
# 4. 阶段二：Instruction SFT（全量 SFT vs LoRA SFT，同一预训练起点）
# =====================================================================
def run_instruction_sft(
    mode: str,
    vocab: GPTVocab,
    model_cfg: dict,
    pretrained_ckpt: Path,
    device: torch.device,
    num_epochs: int = 50,
    batch_size: int = 4,
    lr: float = 1e-3,
    lora_r: int = 4,
    lora_alpha: float = 8.0,
    show_sample_mask: bool = False,
) -> Dict[str, object]:
    """
    mode:
      - "full": 全量 SFT（更新 GPTModel 100% 参数，包括主干与 lm_head）
      - "lora": LoRA SFT（冻结 GPTModel 全部原始权重，仅训练每层 W_q/W_v 的低秩旁路 A、B）
    """
    torch.manual_seed(123)
    train_ds = SFTDataset(SFT_TRAIN, vocab, max_seq_len=32)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    if show_sample_mask:
        sx, sy = train_ds[0]
        valid_n = (sx != vocab.pad_idx).sum().item()
        pairs_str = [
            f"{vocab.to_tokens(xi)} -> {vocab.to_tokens(yi) if yi != -100 else '[-100屏蔽]'}"
            for xi, yi in zip(sx[:valid_n].tolist(), sy[:valid_n].tolist())
        ]
        print("示例 SFT 样本 Prompt Loss Masking 对齐核查（仅 <assistant> 之后计入损失）:")
        print("  " + " | ".join(pairs_str[:7]))
        print("  " + " | ".join(pairs_str[7:14]))
        if len(pairs_str) > 14:
            print("  " + " | ".join(pairs_str[14:]))
        print()

    model = GPTModel(vocab_size=len(vocab), pad_idx=vocab.pad_idx, **model_cfg).to(device)
    model.load_checkpoint(str(pretrained_ckpt), map_location=device)

    if mode == "lora":
        inject_lora_to_gpt(model, r=lora_r, alpha=lora_alpha, lora_dropout=0.05)
        model.to(device)
    elif mode != "full":
        raise ValueError(f"不支持的 SFT 模式: {mode}")

    # 记录第 0 层原始 W_q 权重快照，微调后计算 L2 变化量以验证冻结/全量更新行为
    wq_layer = model.blocks[0].self_attn.W_q
    base_wq_param = wq_layer.base_layer.weight if hasattr(wq_layer, "base_layer") else wq_layer.weight
    wq_before = base_wq_param.detach().clone()

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.01)
    criterion = nn.CrossEntropyLoss(ignore_index=-100)

    final_sft_loss = 0.0
    for epoch in range(1, num_epochs + 1):
        model.train()
        total_loss = 0.0
        total_active = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits, _ = model(x)
            loss = criterion(logits.reshape(-1, len(vocab)), y.reshape(-1))
            loss.backward()
            nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
            optimizer.step()

            active = (y != -100).sum().item()
            total_loss += loss.item() * active
            total_active += active
        final_sft_loss = total_loss / total_active

    wq_delta = (base_wq_param.detach() - wq_before).norm().item()
    trainable_cnt, total_cnt = count_parameters(model)
    train_acc, _ = evaluate_sft(model, SFT_TRAIN, vocab, device)
    test_acc, test_details = evaluate_sft(model, SFT_TEST, vocab, device)

    return {
        "model": model,
        "trainable": trainable_cnt,
        "total": total_cnt,
        "ratio": 100.0 * trainable_cnt / total_cnt,
        "wq_delta": wq_delta,
        "final_loss": final_sft_loss,
        "train_acc": train_acc,
        "test_acc": test_acc,
        "test_details": test_details,
    }


# =====================================================================
# 5. 严格数值等价性校验（KV Cache 等价性 + LoRA 合并等价性）
# =====================================================================
@torch.no_grad()
def verify_kv_cache_equivalence(
    model: GPTModel,
    test_pairs: List[Tuple[str, str]],
    vocab: GPTVocab,
    device: torch.device,
    max_new_tokens: int = 10,
) -> float:
    """
    严格对比 use_cache=True（Prefill + 单步 Decode）与 use_cache=False（每步全量重算）：
    1. 断言生成的词元序列 ID 100% 完全相同；
    2. 断言每一步的词表 logits 最大绝对误差 < 1e-5。
    """
    model.eval()
    max_abs_diff = 0.0

    for prompt_text, _ in test_pairs:
        prompt_tokens = build_sft_prompt(prompt_text.split())
        input_ids = torch.tensor([vocab[prompt_tokens]], dtype=torch.long, device=device)

        out_cache, logits_cache = model.generate(
            input_ids=input_ids,
            max_new_tokens=max_new_tokens,
            eos_idx=vocab.eos_idx,
            temperature=0.0,
            use_cache=True,
            return_step_logits=True,
        )
        out_nocache, logits_nocache = model.generate(
            input_ids=input_ids,
            max_new_tokens=max_new_tokens,
            eos_idx=vocab.eos_idx,
            temperature=0.0,
            use_cache=False,
            return_step_logits=True,
        )

        assert torch.equal(out_cache, out_nocache), (
            f"KV Cache 生成 token ID 不一致: cache={out_cache.tolist()} vs nocache={out_nocache.tolist()}"
        )
        assert len(logits_cache) == len(logits_nocache) and len(logits_cache) > 1, (
            "KV Cache 校验步数异常"
        )
        for step_lc, step_lnc in zip(logits_cache, logits_nocache):
            diff = (step_lc - step_lnc).abs().max().item()
            if diff > max_abs_diff:
                max_abs_diff = diff

    assert max_abs_diff < 1e-5, f"KV Cache 数值误差超标: {max_abs_diff:.2e} >= 1e-5"
    return max_abs_diff


@torch.no_grad()
def verify_lora_merge_equivalence(
    lora_model: GPTModel,
    base_total_params: int,
    test_pairs: List[Tuple[str, str]],
    vocab: GPTVocab,
    device: torch.device,
) -> Tuple[int, int, float]:
    """
    验证 merge_lora_in_gpt 合并前后：
    1. 前向 logits 数值最大绝对误差 < 1e-5；
    2. 总参数量严格还原为原始 GPTModel 的参数量（零额外推理开销）。
    """
    lora_model.eval()
    batch_seqs = []
    max_len = 0
    for prompt_text, _ in test_pairs:
        toks = build_sft_prompt(prompt_text.split())
        ids = vocab[toks]
        max_len = max(max_len, len(ids))
        batch_seqs.append(ids)
    padded = [ids + [vocab.pad_idx] * (max_len - len(ids)) for ids in batch_seqs]
    sample_tokens = torch.tensor(padded, dtype=torch.long, device=device)

    _, params_before = count_parameters(lora_model)
    logits_before, _ = lora_model(sample_tokens)

    merge_lora_in_gpt(lora_model)

    _, params_after = count_parameters(lora_model)
    logits_after, _ = lora_model(sample_tokens)

    max_abs_diff = (logits_before - logits_after).abs().max().item()
    assert params_after == base_total_params, (
        f"LoRA 合并后参数量未还原: {params_after} != {base_total_params}"
    )
    assert max_abs_diff < 1e-5, f"LoRA 合并数值误差超标: {max_abs_diff:.2e} >= 1e-5"
    return params_before, params_after, max_abs_diff


# =====================================================================
# 6. 主流程入口
# =====================================================================
if __name__ == "__main__":
    t_start = time.perf_counter()
    torch.manual_seed(42)
    random.seed(42)

    # 构建统一词表（覆盖预训练无标签语料 + 指令格式词元，确保指令词不会被映射成 <unk>；
    # 注意：阶段一训练只使用 UNLABELED_PASSAGES，完全不含任何指令对或问答标签）
    vocab_corpus = [p.split() for p in UNLABELED_PASSAGES] + [
        prompt.split() + answer.split() for prompt, answer in SFT_TRAIN
    ]
    vocab = GPTVocab(vocab_corpus, min_freq=1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(
        f"[环境与数据统计] device={device} | 词表大小={len(vocab)} | "
        f"阶段一无标签段落={len(UNLABELED_PASSAGES)} | "
        f"阶段二 SFT 训练集={len(SFT_TRAIN)} 条 | 未见词测试集={len(SFT_TEST)} 条\n"
    )

    # 微型经典 GPT-2 超参数（遵循 ffn_hidden = 4 * d_model，便于 CPU 秒级完整复现）
    model_cfg = dict(
        d_model=64,
        num_heads=4,
        ffn_hidden=256,
        num_layers=2,
        max_len=64,
        dropout=0.1,
    )
    pretrained_ckpt = Path(__file__).resolve().parent / "gpt_pretrained.pt"

    # ---- 阶段一：CLM 无标签自监督预训练 ----
    base_model, pretrain_loss, pretrain_ppl = run_clm_pretraining(
        vocab=vocab,
        model_cfg=model_cfg,
        save_path=pretrained_ckpt,
        device=device,
        num_epochs=65,
        batch_size=32,
        lr=3e-3,
    )
    _, base_total_params = count_parameters(base_model)

    # 先评估“仅预训练基座（未做 SFT）”在未见指令测试集上的表现
    base_train_acc, _ = evaluate_sft(base_model, SFT_TRAIN, vocab, device)
    base_test_acc, base_test_details = evaluate_sft(base_model, SFT_TEST, vocab, device)

    # ---- 阶段二：同一预训练起点，对比 Full SFT vs LoRA SFT ----
    print("=" * 78)
    print("【阶段二】Instruction SFT 指令微调对比（全量 SFT vs LoRA SFT）")
    print("=" * 78)

    full_res = run_instruction_sft(
        mode="full",
        vocab=vocab,
        model_cfg=model_cfg,
        pretrained_ckpt=pretrained_ckpt,
        device=device,
        num_epochs=45,
        batch_size=8,
        lr=1.5e-3,
        show_sample_mask=True,
    )

    lora_res = run_instruction_sft(
        mode="lora",
        vocab=vocab,
        model_cfg=model_cfg,
        pretrained_ckpt=pretrained_ckpt,
        device=device,
        num_epochs=80,
        batch_size=8,
        lr=5e-3,
        lora_r=4,
        lora_alpha=8.0,
        show_sample_mask=False,
    )

    # ---- 汇总对比表格 ----
    print("三模型同起点对比（16 条 SFT 训练样本 -> 12 条未见评价词测试指令）:")
    print("-" * 98)
    print(
        f"  {'模型 / 方法':<26s} | {'可训参数 / 总参数 (占比)':<26s} "
        f"| {'W_q变化':<8s} | {'Train Acc':<9s} | {'Test Acc':<8s}"
    )
    print("-" * 98)
    print(
        f"  {'Pretrained Base (无SFT)':<26s} | "
        f"{0:>7d} / {base_total_params:<7d} ({0.0:5.2f}%)  "
        f"| {0.0:8.4f} | {base_train_acc:9.2%} | {base_test_acc:8.2%}"
    )
    print(
        f"  {'Full SFT (全量微调)':<26s} | "
        f"{full_res['trainable']:>7d} / {full_res['total']:<7d} ({full_res['ratio']:5.2f}%)  "
        f"| {full_res['wq_delta']:8.4f} | {full_res['train_acc']:9.2%} | {full_res['test_acc']:8.2%}"
    )
    print(
        f"  {'LoRA SFT (W_q/W_v, r=4)':<26s} | "
        f"{lora_res['trainable']:>7d} / {lora_res['total']:<7d} ({lora_res['ratio']:5.2f}%)  "
        f"| {lora_res['wq_delta']:8.4f} | {lora_res['train_acc']:9.2%} | {lora_res['test_acc']:8.2%}"
    )
    print("-" * 98)

    # ---- 展示未见测试指令上的三方逐条生成对比 ----
    print("\n--- 未见评价词测试指令：三方生成结果并排对比（抽取正/负各 2 条） ---")
    show_indices = [0, 1, 6, 7]
    for idx in show_indices:
        prompt_text, gold = SFT_TEST[idx]
        base_pred = base_test_details[idx][2]
        full_pred = full_res["test_details"][idx][2]
        lora_pred = lora_res["test_details"][idx][2]
        print(f"  [Prompt {idx + 1:02d}] <user> {prompt_text} <assistant>")
        print(f"    参考答案       : {gold}")
        print(f"    Pretrained Base: {base_pred}")
        print(f"    Full SFT       : {full_pred}")
        print(f"    LoRA SFT       : {lora_pred}")

    # ---- 严格数值校验 1：KV Cache 增量推理等价性 ----
    print("\n" + "=" * 78)
    print("【严格校验 1】KV Cache 数值等价性（use_cache=True vs use_cache=False）")
    print("=" * 78)
    kv_max_diff = verify_kv_cache_equivalence(
        model=full_res["model"],
        test_pairs=SFT_TEST[:4],
        vocab=vocab,
        device=device,
        max_new_tokens=10,
    )
    print(f"  [PASS] 4 条测试指令多步解码 token ID 100% 一致，逐步 logits 最大绝对误差 = {kv_max_diff:.2e} (< 1e-5)")

    # ---- 严格数值校验 2：LoRA 无损合并等价性 ----
    print("\n" + "=" * 78)
    print("【严格校验 2】LoRA 权重无损合并（merge_lora_in_gpt 前后一致性）")
    print("=" * 78)
    params_before, params_after, merge_max_diff = verify_lora_merge_equivalence(
        lora_model=lora_res["model"],
        base_total_params=base_total_params,
        test_pairs=SFT_TEST[:4],
        vocab=vocab,
        device=device,
    )
    merged_test_acc, _ = evaluate_sft(lora_res["model"], SFT_TEST, vocab, device)
    print(f"  合并前总参数量: {params_before:,}（含 LoRA 旁路 A、B）")
    print(f"  合并后总参数量: {params_after:,}（严格还原为原始 GPTModel 参数量，零额外推理开销）")
    print(f"  [PASS] 合并前后 logits 最大绝对误差 = {merge_max_diff:.2e} (< 1e-5) | 合并后测试集准确率 = {merged_test_acc:.2%}")

    elapsed = time.perf_counter() - t_start
    print(f"\n[全部完成] 总耗时: {elapsed:.2f}s")
