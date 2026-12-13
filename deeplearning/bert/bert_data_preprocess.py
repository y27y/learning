"""
BERT 预训练数据预处理完整流水线（纯 PyTorch，对照 d2l 14.9 思路并衔接现代工程写法）。

整条流水线分成 4 个阶段，把“原始纯文本段落”一步步变成能直接送进 BERTModel 的批次张量：
  1. 文本清洗、分句与词表构建（过滤短行和单句段落，保留 5 个特殊词元）
  2. NSP 句对构造（50% 真实相邻句 / 50% 跨段随机句，过滤超长句对，拼接 <cls>/<sep>）
  3. MLM 掩码替换（排除特殊词元，随机挑约 15% 的位置，按 80% <mask> / 10% 随机词 / 10% 原词替换）
  4. 定长补齐与 DataLoader 打包（tokens 补 <pad>，mlm_labels 补 -100，封装成 Dataset）
"""

import collections
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from torch.utils.data import DataLoader, Dataset


# =====================================================================
# 0. 复用输入格式拼接工具与词表类
# =====================================================================
def get_tokens_and_segments(
    tokens_a: List[str], tokens_b: Optional[List[str]] = None
) -> Tuple[List[str], List[int]]:
    """拼接单句或句对，并生成 0/1 段索引列表"""
    tokens = ["<cls>"] + list(tokens_a) + ["<sep>"]
    segments = [0] * (len(tokens_a) + 2)
    if tokens_b is not None:
        tokens += list(tokens_b) + ["<sep>"]
        segments += [1] * (len(tokens_b) + 1)
    return tokens, segments


class Vocab:
    """词表：固定索引 0~4 为 BERT 的 5 个特殊词元"""

    SPECIAL_TOKENS = ["<pad>", "<unk>", "<cls>", "<sep>", "<mask>"]

    def __init__(self, sentences: List[List[str]], min_freq: int = 1):
        counter = collections.Counter(tok for sent in sentences for tok in sent)
        self.idx_to_token = list(self.SPECIAL_TOKENS)
        self.token_to_idx: Dict[str, int] = {
            tok: idx for idx, tok in enumerate(self.idx_to_token)
        }
        # 按词频降序过滤低频词并分配整数索引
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


# =====================================================================
# 1. 原始文本读取、清洗与分句（模拟 WikiText-2 格式，也支持读取本地文件）
# =====================================================================
def parse_paragraphs(raw_lines: List[str]) -> List[List[List[str]]]:
    """
    将原始文本行清洗并拆成三级嵌套结构：段落 -> 句子 -> 词元列表。

    处理规则（与 d2l 14.9 的 _read_wiki 保持一致）：
    1. 去掉首尾空白并转小写；
    2. 按 " . " 把一段话切成多个句子（WikiText 中标点两侧已有空格）；
    3. 过滤掉少于 2 个句子的行（如空行、文章标题、单句段），因为 NSP 需要至少 2 句才能配成相邻句对；
    4. 对每个句子按空白切词，去掉空字符串。
    """
    paragraphs: List[List[List[str]]] = []
    for line in raw_lines:
        text = line.strip().lower()
        if not text:
            continue
        # 按 " . " 拆句；末尾如果带单个句号也清理掉
        raw_sents = [s.strip(" .") for s in text.split(" . ")]
        # 过滤掉切完之后变成空的碎片，再按空格分词
        tokenized_sents = [s.split() for s in raw_sents if s.strip()]
        # 至少包含 2 个句子，才能用于构造 NSP 相邻句对
        if len(tokenized_sents) >= 2:
            paragraphs.append(tokenized_sents)
    return paragraphs


def read_paragraphs_from_file(file_path: str) -> List[List[List[str]]]:
    """如果本地已有 WikiText-2 的 wiki.train.tokens 文件，可直接用该函数读取"""
    lines = Path(file_path).read_text(encoding="utf-8").splitlines()
    return parse_paragraphs(lines)


# =====================================================================
# 2. 构造下一句预测（NSP）句对
# =====================================================================
def get_next_sentence(
    sentence: List[str],
    next_sentence: List[str],
    paragraphs: List[List[List[str]]],
    current_para_idx: int,
    rng: random.Random,
) -> Tuple[List[str], List[str], bool]:
    """
    按 50% / 50% 概率决定返回真实下一句（is_next=True）还是跨段随机句（is_next=False）。
    """
    if rng.random() < 0.5:
        return sentence, next_sentence, True

    # 负样本：从“其他段落”中随机抽一段，再从那段里随机抽一句
    # （避开当前段落，避免不小心抽到同一段里的真实上下文）
    other_para_indices = [i for i in range(len(paragraphs)) if i != current_para_idx]
    rand_para = paragraphs[rng.choice(other_para_indices)]
    rand_sent = rng.choice(rand_para)
    return sentence, rand_sent, False


def get_nsp_data_from_paragraphs(
    paragraphs: List[List[List[str]]],
    max_len: int,
    rng: random.Random,
) -> List[Tuple[List[str], List[int], bool]]:
    """
    遍历所有段落的相邻句，生成满足长度限制的 NSP 样本列表。
    每个元素为: (tokens, segments, is_next)
    """
    nsp_data: List[Tuple[List[str], List[int], bool]] = []
    for para_idx, paragraph in enumerate(paragraphs):
        for i in range(len(paragraph) - 1):
            tokens_a, tokens_b, is_next = get_next_sentence(
                paragraph[i], paragraph[i + 1], paragraphs, para_idx, rng
            )
            # +3 是给拼接时必加的 1 个 <cls> 和 2 个 <sep> 留出位置
            if len(tokens_a) + len(tokens_b) + 3 > max_len:
                continue
            tokens, segments = get_tokens_and_segments(tokens_a, tokens_b)
            nsp_data.append((tokens, segments, is_next))
    return nsp_data


# =====================================================================
# 3. 构造掩码语言模型（MLM）样本（80% <mask> / 10% 随机词 / 10% 原词）
# =====================================================================
def replace_mlm_tokens(
    tokens: List[str],
    candidate_pred_positions: List[int],
    num_mlm_preds: int,
    vocab: Vocab,
    rng: random.Random,
) -> Tuple[List[str], List[Tuple[int, str]]]:
    """
    对一条序列执行 BERT 经典的 80% / 10% / 10% 掩码替换。

    返回:
        mlm_input_tokens: 替换后的新词元列表（不修改原 tokens）
        pred_positions_and_labels: [(被选中的位置下标, 真实原词), ...]
    """
    # 复制一份列表，避免原地修改破坏原始序列
    mlm_input_tokens = list(tokens)
    pred_positions_and_labels: List[Tuple[int, str]] = []

    # 复制并打乱候选位置，再依次挑选 num_mlm_preds 个
    shuffled_positions = list(candidate_pred_positions)
    rng.shuffle(shuffled_positions)

    # 普通词元在词表中的起始下标（跳过 0~4 的特殊词元，避免随机词抽到 <pad>/<mask>）
    first_normal_idx = len(Vocab.SPECIAL_TOKENS)

    for pos in shuffled_positions:
        if len(pred_positions_and_labels) >= num_mlm_preds:
            break

        orig_token = tokens[pos]
        p = rng.random()
        if p < 0.8:
            # 80%：替换为 <mask>
            masked_token = "<mask>"
        elif p < 0.9:
            # 10%：保持原词不变（但仍纳入预测目标，缓解预训练与微调分布不一致）
            masked_token = orig_token
        else:
            # 10%：替换为词表中的随机普通词元
            rand_id = rng.randint(first_normal_idx, len(vocab) - 1)
            masked_token = vocab.to_tokens(rand_id)

        mlm_input_tokens[pos] = masked_token
        pred_positions_and_labels.append((pos, orig_token))

    return mlm_input_tokens, pred_positions_and_labels


def get_mlm_data_from_tokens(
    tokens: List[str],
    vocab: Vocab,
    max_pred_len: int,
    rng: random.Random,
) -> Tuple[List[int], List[int], List[int]]:
    """
    为单条拼接好的序列构造 MLM 输入 ID、待预测位置下标和真实标签 ID。
    """
    # 特殊词元 <cls> 和 <sep> 不参与遮蔽预测
    candidate_pred_positions = [
        i for i, tok in enumerate(tokens) if tok not in ("<cls>", "<sep>")
    ]
    # 约遮蔽 15% 的词元；至少 1 个（防全 -100 导致 CrossEntropyLoss 出 NaN），最多 max_pred_len 个
    num_mlm_preds = min(max_pred_len, max(1, round(len(tokens) * 0.15)))

    mlm_input_tokens, pred_positions_and_labels = replace_mlm_tokens(
        tokens, candidate_pred_positions, num_mlm_preds, vocab, rng
    )
    # 按位置下标从小到大排序，阅读和调试更直观
    pred_positions_and_labels.sort(key=lambda x: x[0])

    pred_positions = [pos for pos, _ in pred_positions_and_labels]
    mlm_pred_labels = [label for _, label in pred_positions_and_labels]

    return vocab[mlm_input_tokens], pred_positions, vocab[mlm_pred_labels]


# =====================================================================
# 4. 定长补齐与 PyTorch Dataset / DataLoader 打包
# =====================================================================
def pad_bert_inputs(
    examples: List[Tuple[List[int], List[int], List[int], List[int], bool]],
    max_len: int,
    max_pred_len: int,
    pad_idx: int,
) -> Tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """
    将变长的预训练样本列表补齐成规整张量，供 Dataset 直接索引。

    注：d2l 教材里会额外返回一个全 1/0 的 mlm_weights 用来手乘损失；
    现代 PyTorch 更推荐直接把无效预测槽位的标签填成 -100，配合
    nn.CrossEntropyLoss(ignore_index=-100) 自动跳过，少传一个张量且更不易出错。
    """
    all_token_ids = []
    all_segments = []
    all_padding_masks = []
    all_pred_positions = []
    all_mlm_labels = []
    all_nsp_labels = []

    for token_ids, pred_positions, mlm_label_ids, segments, is_next in examples:
        seq_pad_len = max_len - len(token_ids)
        pred_pad_len = max_pred_len - len(pred_positions)

        # 1. 序列级补齐到 max_len
        padded_tokens = token_ids + [pad_idx] * seq_pad_len
        padded_segments = segments + [0] * seq_pad_len
        # True 表示该位置是 <pad>（与 BERTModel 的 key_padding_mask 约定一致）
        padding_mask = [False] * len(token_ids) + [True] * seq_pad_len

        # 2. MLM 预测槽位补齐到 max_pred_len（位置填 0 防越界，标签填 -100 防计入损失）
        padded_pred_pos = pred_positions + [0] * pred_pad_len
        padded_mlm_labels = mlm_label_ids + [-100] * pred_pad_len

        all_token_ids.append(padded_tokens)
        all_segments.append(padded_segments)
        all_padding_masks.append(padding_mask)
        all_pred_positions.append(padded_pred_pos)
        all_mlm_labels.append(padded_mlm_labels)
        all_nsp_labels.append(int(is_next))

    return (
        torch.tensor(all_token_ids, dtype=torch.long),        # (N, max_len)
        torch.tensor(all_segments, dtype=torch.long),         # (N, max_len)
        torch.tensor(all_padding_masks, dtype=torch.bool),    # (N, max_len)
        torch.tensor(all_pred_positions, dtype=torch.long),   # (N, max_pred_len)
        torch.tensor(all_mlm_labels, dtype=torch.long),       # (N, max_pred_len)
        torch.tensor(all_nsp_labels, dtype=torch.long),       # (N,)
    )


class BERTPretrainDataset(Dataset):
    """
    静态预处理版 BERT 预训练数据集（与 d2l 14.9 的 _WikiTextDataset 结构一致）：
    在 __init__ 中一次性完成 NSP 配对、MLM 替换和定长补齐，训练时 __getitem__ 直接切片返回。
    """

    def __init__(
        self,
        paragraphs: List[List[List[str]]],
        max_len: int = 32,
        min_freq: int = 1,
        seed: int = 42,
    ):
        rng = random.Random(seed)
        # 1. 展平所有句子，构建词表
        all_sentences = [sent for para in paragraphs for sent in para]
        self.vocab = Vocab(all_sentences, min_freq=min_freq)

        # 2. 构造 NSP 句对
        nsp_examples = get_nsp_data_from_paragraphs(paragraphs, max_len, rng)

        # 3. 对每条句对做 MLM 掩码替换
        max_pred_len = max(1, round(max_len * 0.15))
        full_examples = []
        for tokens, segments, is_next in nsp_examples:
            token_ids, pred_positions, mlm_label_ids = get_mlm_data_from_tokens(
                tokens, self.vocab, max_pred_len, rng
            )
            full_examples.append(
                (token_ids, pred_positions, mlm_label_ids, segments, is_next)
            )

        # 4. 统一补齐成张量
        (
            self.all_token_ids,
            self.all_segments,
            self.all_padding_masks,
            self.all_pred_positions,
            self.all_mlm_labels,
            self.all_nsp_labels,
        ) = pad_bert_inputs(
            full_examples, max_len, max_pred_len, pad_idx=self.vocab.pad_idx
        )

    def __len__(self) -> int:
        return self.all_token_ids.size(0)

    def __getitem__(self, idx: int):
        return (
            self.all_token_ids[idx],
            self.all_segments[idx],
            self.all_padding_masks[idx],
            self.all_pred_positions[idx],
            self.all_mlm_labels[idx],
            self.all_nsp_labels[idx],
        )


# =====================================================================
# 5. 运行演示：逐步打印每个阶段的中间数据形态
# =====================================================================
if __name__ == "__main__":
    # 模拟 WikiText-2 风格的原始文本行（包含空行、标题行、单句段和多句段）
    raw_wiki_lines = [
        "",
        " = Deep Learning = ",
        "Only one sentence in this line .",
        "Transformer relies entirely on self attention . It removes recurrence and convolution . The architecture enables parallel training .",
        "BERT keeps only the transformer encoder . It learns bidirectional context from unlabeled text . Then fine tuning adapts it to downstream tasks .",
        "PyTorch uses dynamic computation graphs . Autograd tracks operations on tensors automatically . Developers can debug models like normal Python code .",
        "Attention weights sum to one along the key dimension . Padding masks prevent tokens from attending to pad positions .",
    ]

    print("=== 阶段 1：原始文本清洗、分句与词表构建 ===")
    paragraphs = parse_paragraphs(raw_wiki_lines)
    print(f"原始行数: {len(raw_wiki_lines)} -> 保留有效段落数(>=2句): {len(paragraphs)}")
    print("第 0 段分句结果:", paragraphs[0])

    all_sents = [s for p in paragraphs for s in p]
    vocab = Vocab(all_sents, min_freq=1)
    print(f"词表大小: {len(vocab)}，前 10 个词元: {vocab.idx_to_token[:10]}\n")

    print("=== 阶段 2：NSP 句对构造 ===")
    rng = random.Random(42)
    max_len = 32
    nsp_examples = get_nsp_data_from_paragraphs(paragraphs, max_len=max_len, rng=rng)
    print(f"生成 NSP 样本总数: {len(nsp_examples)}")
    tok0, seg0, is_next0 = nsp_examples[0]
    print("样本 0 tokens  :", tok0)
    print("样本 0 segments:", seg0)
    print(f"样本 0 is_next : {is_next0}\n")

    print("=== 阶段 3：MLM 掩码替换（80% / 10% / 10%） ===")
    max_pred_len = max(1, round(max_len * 0.15))
    masked_ids, pred_pos, mlm_labels = get_mlm_data_from_tokens(
        tok0, vocab, max_pred_len=max_pred_len, rng=rng
    )
    print("替换前:", tok0)
    print("替换后:", vocab.to_tokens(masked_ids))
    print("待预测位置:", pred_pos)
    print("真实原词  :", vocab.to_tokens(mlm_labels), "\n")

    print("=== 阶段 4：Dataset 定长补齐与 DataLoader 批次打包 ===")
    dataset = BERTPretrainDataset(paragraphs, max_len=max_len, min_freq=1, seed=42)
    loader = DataLoader(dataset, batch_size=4, shuffle=False)

    batch = next(iter(loader))
    tokens_b, segs_b, pad_mask_b, pred_pos_b, mlm_y_b, nsp_y_b = batch
    print(f"tokens_b 形状   : {tuple(tokens_b.shape)}   (B, max_len)")
    print(f"segs_b 形状     : {tuple(segs_b.shape)}   (B, max_len)")
    print(f"pad_mask_b 形状 : {tuple(pad_mask_b.shape)}   (B, max_len), True=<pad>")
    print(f"pred_pos_b 形状 : {tuple(pred_pos_b.shape)}    (B, max_pred_len)")
    print(f"mlm_y_b 形状    : {tuple(mlm_y_b.shape)}    (B, max_pred_len), -100=忽略")
    print(f"nsp_y_b 形状    : {tuple(nsp_y_b.shape)}       (B,)")
    print("\n第 0 条样本补齐后的 mlm_labels:", mlm_y_b[0].tolist())
    print("第 0 条样本补齐后的 pred_pos  :", pred_pos_b[0].tolist())
