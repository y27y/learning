"""
BERT 两阶段完整样例：阶段一「自监督预训练（MLM + NSP）」-> 阶段二「下游情感分类微调」。

【本样例的教学设计】
用一个统一的“短影评”场景，直观串起预训练与微调的完整链路：
1. 阶段一（预训练）：
   - 只提供「无标签」的影评段落（模型完全不知道哪段是正面、哪段是负面）；
   - 通过 MLM（15% 掩码 + 80%/10%/10% 替换策略）和 NSP（50% 真实相邻句对 / 50% 随机句对）
     进行自监督预训练，让模型学会上下文语义和句间一致性；
   - 预训练结束后，只保存主干权重（encoder + pooler），丢弃 mlm_head 和 nsp_head。
2. 阶段二（微调）：
   - 构造一个「极小规模」的有标签单句情感分类训练集（正/负各 4 句），
     以及一个包含“微调训练集里从未出现过的评价词（但预训练语料中见过）”的测试集；
   - 加载阶段一保存的主干权重，接上新的 2 分类头，用较小学习率端到端微调全部参数；
   - 最后附带“不加载预训练权重、直接从零训练”的基线对照，帮助直观理解预训练的价值。

运行方式：
    python Attention_is_all_you_need/bert/pretrain_and_finetune.py
"""

import random
from pathlib import Path
from typing import List, Tuple

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from bert_model import (
    BERTForPreTraining,
    BERTForSequenceClassification,
    Vocab,
    get_tokens_and_segments,
)


# =====================================================================
# 0. 构造统一领域的演示语料（无标签段落用于预训练；少量有标签单句用于微调）
# =====================================================================
def build_unlabeled_paragraphs(seed: int = 42) -> List[List[str]]:
    """
    构造一批「无标签」短影评段落用于阶段一自监督预训练（每段 3 句，句间语义连贯）。

    注意：预训练阶段完全不给任何“正面/负面”标签！
    模型只能靠完形填空（MLM）和句间连贯性判断（NSP），自己从语境共现中发现：
    - great / good / wonderful / brilliant / warm / sweet / lovely / fun / love / enjoy / recommend
      经常一起出现；
    - bad / poor / terrible / awful / dull / slow / noisy / messy / boring / hate / skip / waste
      经常一起出现。
    """
    rng = random.Random(seed)
    pos_adj = ["great", "good", "fun", "nice", "wonderful", "brilliant", "warm", "sweet", "lovely", "happy"]
    pos_verb = ["love", "enjoy", "recommend"]
    neg_adj = ["bad", "poor", "boring", "weak", "terrible", "awful", "dull", "slow", "noisy", "messy"]
    neg_verb = ["hate", "skip", "dislike"]

    nouns = ["movie", "film", "story", "plot", "acting", "music"]
    subjects = ["we", "i", "everyone"]

    paragraphs: List[List[str]] = []
    # 生成 80 段语义连贯的影评段落（40 段偏好评语境 + 40 段偏差评语境，全部无标签）
    # 每段内随机打乱句式顺序，避免 NSP 走“按句式位置作弊”的捷径，迫使模型真正理解语境连贯性
    for _ in range(40):
        a1, a2, a3, a4 = rng.sample(pos_adj, 4)
        n1, n2, n3 = rng.sample(nouns, 3)
        v1 = rng.choice(pos_verb)
        s1 = rng.choice(subjects)
        sents = [
            f"the {n1} is {a1} and {a2}",
            f"the {n2} feels {a3} and {a4}",
            f"{s1} {v1} this {a1} {n3}",
        ]
        rng.shuffle(sents)
        paragraphs.append(sents)

    for _ in range(40):
        a1, a2, a3, a4 = rng.sample(neg_adj, 4)
        n1, n2, n3 = rng.sample(nouns, 3)
        v1 = rng.choice(neg_verb)
        s1 = rng.choice(subjects)
        sents = [
            f"the {n1} is {a1} and {a2}",
            f"the {n2} feels {a3} and {a4}",
            f"{s1} {v1} this {a1} {n3}",
        ]
        rng.shuffle(sents)
        paragraphs.append(sents)

    rng.shuffle(paragraphs)
    return paragraphs


UNLABELED_PARAGRAPHS: List[List[str]] = build_unlabeled_paragraphs(seed=42)

# 阶段二：下游情感分类「微调训练集」（刻意只给极少样本，且只覆盖部分评价词）
# 标签约定：1 = 正面评价，0 = 负面评价
FINETUNE_TRAIN: List[Tuple[str, int]] = [
    ("the movie is great and fun", 1),
    ("the acting feels good and nice", 1),
    ("we love this great film", 1),
    ("the story is good and happy", 1),
    ("the movie is bad and boring", 0),
    ("the acting feels poor and weak", 0),
    ("we hate this bad film", 0),
    ("the story is poor and boring", 0),
]

# 阶段二：下游情感分类「测试集」（正负句式完全对称，共 12 句）
# 注意：测试句里的核心评价词（wonderful / brilliant / warm / sweet / lovely / enjoy / recommend
# vs terrible / awful / dull / slow / noisy / messy / skip / dislike）在微调训练集中【从未出现过】！
# 它们只在阶段一的无标签预训练语料中出现过，专门用来验证预训练学到的语义表示能否迁移到下游。
FINETUNE_TEST: List[Tuple[str, int]] = [
    ("the film is wonderful and lovely", 1),
    ("the story is brilliant and warm", 1),
    ("the music feels sweet and lovely", 1),
    ("the plot feels warm and brilliant", 1),
    ("we enjoy this wonderful movie", 1),
    ("everyone recommend this sweet film", 1),
    ("the film is terrible and messy", 0),
    ("the story is awful and dull", 0),
    ("the music feels noisy and slow", 0),
    ("the plot feels dull and awful", 0),
    ("we skip this terrible movie", 0),
    ("everyone dislike this messy film", 0),
]


# =====================================================================
# 1. 阶段一数据管道：NSP 句对采样 + MLM 动态掩码（80% / 10% / 10%）
# =====================================================================
def generate_nsp_pairs(
    paragraphs: List[List[str]], rng: random.Random
) -> List[Tuple[List[str], List[str], int]]:
    """
    从无标签段落中构造 NSP（下一句预测）样本对：
    - 50% 概率取同一段落中相邻的 (句 i, 句 i+1)，标签 is_next = 1
    - 50% 概率从其他段落随机抽一句作为句 B，标签 is_next = 0
    """
    nsp_pairs: List[Tuple[List[str], List[str], int]] = []
    for para_idx, para in enumerate(paragraphs):
        for sent_idx in range(len(para) - 1):
            tokens_a = para[sent_idx].split()
            if rng.random() < 0.5:
                # 正样本：真实下一句
                tokens_b = para[sent_idx + 1].split()
                is_next = 1
            else:
                # 负样本：从其他段落随机抽取一句
                other_idx = rng.choice(
                    [i for i in range(len(paragraphs)) if i != para_idx]
                )
                tokens_b = rng.choice(paragraphs[other_idx]).split()
                is_next = 0
            nsp_pairs.append((tokens_a, tokens_b, is_next))
    return nsp_pairs


def mask_tokens_for_mlm(
    tokens: List[str],
    vocab: Vocab,
    max_pred_len: int,
    rng: random.Random,
) -> Tuple[List[int], List[int], List[int]]:
    """
    实现 BERT 原论文的 MLM 掩码策略（15% 采样 + 80% / 10% / 10% 替换）：
    1. 候选位置排除特殊词元 <cls> 和 <sep>；
    2. 随机挑选约 15%（至少 1 个、最多 max_pred_len 个）位置进行预测；
    3. 对每个选中的位置：
       - 80% 替换为 <mask>；
       - 10% 替换为词表中的随机普通词元；
       - 10% 保持原词不变（但仍需在 MLM 头中预测它，防止模型偷懒只在见到 <mask> 时才思考）。
    返回:
        masked_token_ids: 替换后的完整序列 ID 列表
        pred_positions:   长度为 max_pred_len 的待预测位置索引（不足处补 0）
        mlm_labels:       长度为 max_pred_len 的真实原词 ID（不足处补 -100，CrossEntropyLoss 自动忽略）
    """
    token_ids = vocab[tokens]
    masked_ids = list(token_ids)

    # 仅普通词元可以参与掩码（不遮盖 <cls> 和 <sep>）
    candidate_positions = [
        i for i, tok in enumerate(tokens) if tok not in ("<cls>", "<sep>")
    ]
    rng.shuffle(candidate_positions)

    num_preds = min(max_pred_len, max(1, round(len(candidate_positions) * 0.15)))
    selected_positions = sorted(candidate_positions[:num_preds])

    pred_positions: List[int] = []
    mlm_labels: List[int] = []
    first_normal_idx = len(Vocab.SPECIAL_TOKENS)  # 索引 5 开始是普通词元

    for pos in selected_positions:
        orig_id = token_ids[pos]
        pred_positions.append(pos)
        mlm_labels.append(orig_id)

        p = rng.random()
        if p < 0.8:
            # 80%：替换为 <mask>
            masked_ids[pos] = vocab.mask_idx
        elif p < 0.9:
            # 10%：替换为随机普通词元
            masked_ids[pos] = rng.randint(first_normal_idx, len(vocab) - 1)
        else:
            # 10%：保持原词不变
            masked_ids[pos] = orig_id

    # 将不同样本的预测槽位补齐到固定长度 max_pred_len，无效槽位标签填 -100
    pad_preds = max_pred_len - len(pred_positions)
    pred_positions += [0] * pad_preds
    mlm_labels += [-100] * pad_preds

    return masked_ids, pred_positions, mlm_labels


class BERTPretrainDataset(Dataset):
    """
    BERT 预训练数据集（采用动态掩码 Dynamic Masking）：
    每次 __getitem__ 被调用时实时随机采样 NSP 负例/MLM 掩码，
    这样同一个句对在不同 epoch 会遮住不同的词，相当于免费做数据增强（RoBERTa 做法）。
    """

    def __init__(
        self,
        paragraphs: List[List[str]],
        vocab: Vocab,
        max_seq_len: int = 32,
        max_pred_len: int = 4,
        seed: int = 42,
    ):
        self.paragraphs = paragraphs
        self.vocab = vocab
        self.max_seq_len = max_seq_len
        self.max_pred_len = max_pred_len
        self.rng = random.Random(seed)
        # 预先展开所有句对起始索引：(para_idx, sent_idx)
        self.samples = [
            (p_idx, s_idx)
            for p_idx, para in enumerate(paragraphs)
            for s_idx in range(len(para) - 1)
        ]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        para_idx, sent_idx = self.samples[idx]
        tokens_a = self.paragraphs[para_idx][sent_idx].split()

        # 50% 真实下一句，50% 随机跨段句
        if self.rng.random() < 0.5:
            tokens_b = self.paragraphs[para_idx][sent_idx + 1].split()
            is_next = 1
        else:
            other_idx = self.rng.choice(
                [i for i in range(len(self.paragraphs)) if i != para_idx]
            )
            tokens_b = self.rng.choice(self.paragraphs[other_idx]).split()
            is_next = 0

        # 1. 拼接句对并生成段索引
        tokens, segments = get_tokens_and_segments(tokens_a, tokens_b)
        tokens = tokens[: self.max_seq_len]
        segments = segments[: self.max_seq_len]

        # 2. 对拼接后的序列施加 MLM 动态掩码
        masked_ids, pred_positions, mlm_labels = mask_tokens_for_mlm(
            tokens, self.vocab, self.max_pred_len, self.rng
        )

        # 3. 填充到 max_seq_len
        pad_len = self.max_seq_len - len(masked_ids)
        masked_ids += [self.vocab.pad_idx] * pad_len
        segments += [0] * pad_len

        return (
            torch.tensor(masked_ids, dtype=torch.long),
            torch.tensor(segments, dtype=torch.long),
            torch.tensor(pred_positions, dtype=torch.long),
            torch.tensor(mlm_labels, dtype=torch.long),
            torch.tensor(is_next, dtype=torch.long),
        )


# =====================================================================
# 2. 阶段二数据管道：下游单句情感分类数据集（无 <mask>，segments 全 0）
# =====================================================================
class SentimentDataset(Dataset):
    """下游微调数据集：单句输入 [<cls>, w1, w2, ..., <sep>] + 人工标注的情感类别"""

    def __init__(
        self,
        examples: List[Tuple[str, int]],
        vocab: Vocab,
        max_seq_len: int = 24,
    ):
        self.examples = examples
        self.vocab = vocab
        self.max_seq_len = max_seq_len

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int):
        sentence, label = self.examples[idx]
        # 注意：下游单句分类不传 tokens_b，因此 segments 全为 0，且不做任何 <mask>
        tokens, segments = get_tokens_and_segments(sentence.split())
        token_ids = self.vocab[tokens][: self.max_seq_len]
        segments = segments[: self.max_seq_len]

        pad_len = self.max_seq_len - len(token_ids)
        token_ids += [self.vocab.pad_idx] * pad_len
        segments += [0] * pad_len

        return (
            torch.tensor(token_ids, dtype=torch.long),
            torch.tensor(segments, dtype=torch.long),
            torch.tensor(label, dtype=torch.long),
        )


# =====================================================================
# 3. 阶段一执行函数：自监督预训练 + 预训练能力抽检
# =====================================================================
def run_pretraining(
    vocab: Vocab,
    model_cfg: dict,
    save_path: Path,
    device: torch.device,
    num_epochs: int = 120,
    batch_size: int = 16,
    lr: float = 3e-3,
) -> BERTForPreTraining:
    print("=" * 68)
    print("【阶段一】BERT 自监督预训练（MLM 掩码语言模型 + NSP 下一句预测）")
    print("=" * 68)

    dataset = BERTPretrainDataset(
        UNLABELED_PARAGRAPHS, vocab, max_seq_len=32, max_pred_len=4, seed=42
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    # 展示一条真实送入模型的预训练样本，便于直观核对输入与标签对齐方式
    sample_ids, sample_segs, sample_pos, sample_mlm_y, sample_nsp_y = dataset[0]
    valid_len = (sample_ids != vocab.pad_idx).sum().item()
    print("示例预训练样本（去掉尾部 <pad> 后展示）:")
    print("  输入 tokens   :", vocab.to_tokens(sample_ids[:valid_len].tolist()))
    print("  段索引 segments:", sample_segs[:valid_len].tolist())
    print("  MLM 待预测位置:", sample_pos.tolist())
    print(
        "  MLM 目标标签  :",
        [vocab.to_tokens(y) if y != -100 else "(忽略:-100)" for y in sample_mlm_y.tolist()],
    )
    print(f"  NSP 目标标签  : {sample_nsp_y.item()} (1=真实下一句, 0=随机句)\n")

    model = BERTForPreTraining(vocab_size=len(vocab), pad_idx=vocab.pad_idx, **model_cfg).to(device)
    # ignore_index=-100 会自动屏蔽 MLM 补齐的无效预测槽位
    criterion = nn.CrossEntropyLoss(ignore_index=-100)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    model.train()
    for epoch in range(1, num_epochs + 1):
        sum_mlm, sum_nsp, steps = 0.0, 0.0, 0
        for tokens, segments, pred_pos, mlm_labels, nsp_labels in loader:
            tokens = tokens.to(device)
            segments = segments.to(device)
            pred_pos = pred_pos.to(device)
            mlm_labels = mlm_labels.to(device)
            nsp_labels = nsp_labels.to(device)

            optimizer.zero_grad()
            _, mlm_logits, nsp_logits = model(tokens, segments, pred_pos)

            # MLM 损失: (B, num_preds, V) -> (B * num_preds, V)
            mlm_loss = criterion(mlm_logits.reshape(-1, len(vocab)), mlm_labels.reshape(-1))
            # NSP 损失: (B, 2) vs (B,)
            nsp_loss = criterion(nsp_logits, nsp_labels)
            total_loss = mlm_loss + nsp_loss

            total_loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            sum_mlm += mlm_loss.item()
            sum_nsp += nsp_loss.item()
            steps += 1

        if epoch in (1, 50, 100, 150, num_epochs):
            avg_mlm, avg_nsp = sum_mlm / steps, sum_nsp / steps
            print(
                f"  Pretrain Epoch {epoch:3d}/{num_epochs} | "
                f"total={avg_mlm + avg_nsp:.4f} (mlm={avg_mlm:.4f}, nsp={avg_nsp:.4f})"
            )

    # ---- 预训练能力抽检：验证模型是否真的学会了上下文填空与句间衔接 ----
    inspect_pretrained_model(model, vocab, device)

    # ---- 只保存共享主干（encoder + pooler），丢弃 mlm_head 和 nsp_head ----
    model.save_backbone(str(save_path))
    print(f"\n[权重保存] 已将预训练主干（encoder + pooler）保存到: {save_path.name}\n")
    return model


@torch.no_grad()
def inspect_pretrained_model(
    model: BERTForPreTraining, vocab: Vocab, device: torch.device
) -> None:
    """用两条人工测试句直观检查预训练效果：1) 完形填空 Top-3；2) 句对是否连贯"""
    model.eval()
    print("\n--- 预训练效果抽检 ---")

    # 1. MLM 完形填空抽检
    test_mlm_cases = [
        (["the", "movie", "is", "<mask>", "and", "fun"], ["we", "love", "this", "great", "film"]),
        (["the", "story", "is", "<mask>", "and", "slow"], ["we", "hate", "this", "bad", "film"]),
    ]
    for sent_a, sent_b in test_mlm_cases:
        tokens, segments = get_tokens_and_segments(sent_a, sent_b)
        mask_pos = tokens.index("<mask>")
        tok_t = torch.tensor([vocab[tokens]], dtype=torch.long, device=device)
        seg_t = torch.tensor([segments], dtype=torch.long, device=device)
        pos_t = torch.tensor([[mask_pos]], dtype=torch.long, device=device)

        _, mlm_logits, nsp_logits = model(tok_t, seg_t, pos_t)
        probs = torch.softmax(mlm_logits[0, 0], dim=-1)
        top_probs, top_ids = torch.topk(probs, k=3)
        top_str = ", ".join(
            f"{vocab.to_tokens(i.item())}({p.item():.2f})"
            for i, p in zip(top_ids, top_probs)
        )
        nsp_prob = torch.softmax(nsp_logits[0], dim=-1)[1].item()
        print(f"  MLM 输入: {' '.join(sent_a)} || {' '.join(sent_b)}")
        print(f"      -> <mask> Top-3 预测: {top_str} | NSP(衔接概率)={nsp_prob:.2f}")

    # 2. NSP 负例抽检（正面句后硬接一句负面句）
    tokens, segments = get_tokens_and_segments(
        ["the", "movie", "is", "great", "and", "fun"],
        ["we", "hate", "this", "terrible", "film"],
    )
    tok_t = torch.tensor([vocab[tokens]], dtype=torch.long, device=device)
    seg_t = torch.tensor([segments], dtype=torch.long, device=device)
    pos_t = torch.tensor([[1]], dtype=torch.long, device=device)
    _, _, nsp_logits = model(tok_t, seg_t, pos_t)
    nsp_prob = torch.softmax(nsp_logits[0], dim=-1)[1].item()
    print("  NSP 违和句对: 'the movie is great and fun' || 'we hate this terrible film'")
    print(f"      -> NSP(衔接概率)={nsp_prob:.2f}（越接近 0 说明模型越能识别语境不连贯）")


# =====================================================================
# 4. 阶段二执行函数：下游情感分类微调 + 评估（附“从零训练”对照）
# =====================================================================
@torch.no_grad()
def evaluate_classifier(
    model: BERTForSequenceClassification,
    examples: List[Tuple[str, int]],
    vocab: Vocab,
    device: torch.device,
    verbose: bool = False,
) -> float:
    model.eval()
    correct = 0
    label_names = {0: "负面", 1: "正面"}

    for sentence, label in examples:
        tokens, segments = get_tokens_and_segments(sentence.split())
        tok_t = torch.tensor([vocab[tokens]], dtype=torch.long, device=device)
        seg_t = torch.tensor([segments], dtype=torch.long, device=device)

        logits = model(tok_t, seg_t)  # (1, 2)
        probs = torch.softmax(logits[0], dim=-1)
        pred = int(probs.argmax().item())
        correct += int(pred == label)

        if verbose:
            mark = "OK" if pred == label else "XX"
            print(
                f"  [{mark}] 真实={label_names[label]} 预测={label_names[pred]} "
                f"(置信度={probs[pred].item():.2f}) | {sentence}"
            )

    return correct / len(examples)


def run_finetuning(
    vocab: Vocab,
    model_cfg: dict,
    backbone_path: Path,
    device: torch.device,
    use_pretrained: bool = True,
    num_epochs: int = 35,
    lr: float = 8e-4,
) -> float:
    tag = "加载预训练主干微调 (Pretrain + Fine-tune)" if use_pretrained else "对照实验：不加载预训练、从零训练 (From Scratch)"
    print("=" * 68)
    print(f"【阶段二】下游情感分类 — {tag}")
    print("=" * 68)

    torch.manual_seed(123)
    train_ds = SentimentDataset(FINETUNE_TRAIN, vocab, max_seq_len=24)
    train_loader = DataLoader(train_ds, batch_size=4, shuffle=True)

    model = BERTForSequenceClassification(
        vocab_size=len(vocab), num_classes=2, pad_idx=vocab.pad_idx, **model_cfg
    ).to(device)

    if use_pretrained:
        # 核心迁移步骤：把阶段一学到的 encoder + pooler 权重装入新模型，新 classifier 保持随机初始化
        model.load_pretrained_backbone(str(backbone_path), map_location=device)
        print("  已加载预训练主干权重（encoder + pooler），新接 classifier(d_model -> 2) 随机初始化。")

    # 记录微调前第 0 层注意力 W_q 的权重快照，微调后计算变化量以验证主干参数确实在联合更新
    wq_before = model.encoder.layers[0].self_attn.W_q.weight.detach().clone()

    # 微调通常采用比预训练更小的学习率，温和调整已学到的语义空间
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(1, num_epochs + 1):
        model.train()
        total_loss = 0.0
        for tokens, segments, labels in train_loader:
            tokens = tokens.to(device)
            segments = segments.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            logits = model(tokens, segments)  # (B, 2)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * labels.size(0)

        if epoch in (1, 15, num_epochs):
            train_acc = evaluate_classifier(model, FINETUNE_TRAIN, vocab, device)
            test_acc = evaluate_classifier(model, FINETUNE_TEST, vocab, device)
            print(
                f"  Finetune Epoch {epoch:2d}/{num_epochs} | "
                f"train_loss={total_loss / len(train_ds):.4f} | "
                f"train_acc={train_acc:.2%} | test_acc={test_acc:.2%}"
            )

    wq_delta = (model.encoder.layers[0].self_attn.W_q.weight.detach() - wq_before).norm().item()
    print(f"  [验证端到端微调] 主干第 0 层 W_q 权重变化 L2 范数 = {wq_delta:.4f}（>0 说明主干随任务一起微调）")

    print("\n--- 未见测试集逐句预测结果（含微调训练集未出现过的形容词） ---")
    final_test_acc = evaluate_classifier(model, FINETUNE_TEST, vocab, device, verbose=True)
    print(f"  >> 测试集最终准确率: {final_test_acc:.2%}\n")
    return final_test_acc


# =====================================================================
# 5. 主流程入口
# =====================================================================
if __name__ == "__main__":
    torch.manual_seed(42)
    random.seed(42)

    # 统一使用预训练无标签语料构建词表（微调任务复用同一份词表）
    all_unlabeled_lines = [
        sent.split() for para in UNLABELED_PARAGRAPHS for sent in para
    ]
    vocab = Vocab(all_unlabeled_lines, min_freq=1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(
        f"[环境与数据统计] device={device} | 词表大小={len(vocab)} | "
        f"无标签预训练段落={len(UNLABELED_PARAGRAPHS)} | "
        f"微调训练集={len(FINETUNE_TRAIN)} 句 | 测试集={len(FINETUNE_TEST)} 句\n"
    )

    # 微型 BERT 超参数（方便 CPU/单卡秒级跑完；真实 BERT-Base 为 d=768, H=12, ffn=3072, L=12）
    model_cfg = dict(
        d_model=48,
        num_heads=4,
        ffn_hidden=96,
        num_layers=2,
        max_len=64,
        dropout=0.1,
    )

    backbone_ckpt = Path(__file__).resolve().parent / "bert_pretrained_backbone.pt"

    # 阶段一：无标签自监督预训练 -> 保存主干权重
    run_pretraining(
        vocab=vocab,
        model_cfg=model_cfg,
        save_path=backbone_ckpt,
        device=device,
        num_epochs=180,
        batch_size=32,
        lr=3e-3,
    )

    # 阶段二：加载预训练主干权重 -> 下游情感分类微调
    acc_pretrained = run_finetuning(
        vocab=vocab,
        model_cfg=model_cfg,
        backbone_path=backbone_ckpt,
        device=device,
        use_pretrained=True,
        num_epochs=35,
        lr=8e-4,
    )

    # 附加对照：同样架构与超参数，不加载预训练权重，直接从零训练下游任务
    acc_scratch = run_finetuning(
        vocab=vocab,
        model_cfg=model_cfg,
        backbone_path=backbone_ckpt,
        device=device,
        use_pretrained=False,
        num_epochs=35,
        lr=8e-4,
    )

    print("=" * 68)
    print(
        f"【汇总对比】测试集准确率：预训练 + 微调 = {acc_pretrained:.2%}  vs  从零训练 = {acc_scratch:.2%}"
    )
    print("=" * 68)
