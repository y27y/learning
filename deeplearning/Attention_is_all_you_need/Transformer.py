import collections
import math
import urllib.request
import zipfile
from pathlib import Path
from typing import List, Optional, Tuple

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


# =====================================================================
# 1. 词表与数据预处理（替代 d2l.Vocab / d2l.load_data_nmt）
# =====================================================================
class Vocab:
    """词表：实现词元（token）与整数索引的双向映射"""

    def __init__(
        self,
        tokens=None,
        min_freq: int = 0,
        reserved_tokens: Optional[List[str]] = None,
    ):
        tokens = tokens or []
        reserved_tokens = reserved_tokens or []
        if tokens and isinstance(tokens[0], list):
            tokens = [tok for line in tokens for tok in line]
        counter = collections.Counter(tokens)
        self._token_freqs = sorted(counter.items(), key=lambda x: x[1], reverse=True)

        # 索引 0 固定为 <unk>，其后为 <pad>, <bos>, <eos> 等保留词元
        self.idx_to_token = ["<unk>"] + list(reserved_tokens)
        self.token_to_idx = {tok: idx for idx, tok in enumerate(self.idx_to_token)}
        for token, freq in self._token_freqs:
            if freq < min_freq:
                break
            if token not in self.token_to_idx:
                self.idx_to_token.append(token)
                self.token_to_idx[token] = len(self.idx_to_token) - 1

    def __len__(self) -> int:
        return len(self.idx_to_token)

    def __getitem__(self, tokens):
        if not isinstance(tokens, (list, tuple)):
            return self.token_to_idx.get(tokens, self.unk)
        return [self.__getitem__(tok) for tok in tokens]

    def to_tokens(self, indices):
        if not isinstance(indices, (list, tuple)):
            return self.idx_to_token[indices]
        return [self.idx_to_token[idx] for idx in indices]

    @property
    def unk(self) -> int:
        return 0


def read_data_nmt(data_dir: str = "./data") -> str:
    """下载并读取 d2l 使用的英法机器翻译数据集 fra-eng"""
    data_path = Path(data_dir)
    txt_path = data_path / "fra-eng" / "fra.txt"
    if not txt_path.exists():
        data_path.mkdir(parents=True, exist_ok=True)
        zip_path = data_path / "fra-eng.zip"
        url = "http://d2l-data.s3-accelerate.amazonaws.com/fra-eng.zip"
        print(f"Downloading {url} ...")
        urllib.request.urlretrieve(url, zip_path)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(data_path)
    return txt_path.read_text(encoding="utf-8")


def preprocess_nmt(text: str) -> str:
    """规范化空格、转小写，并在标点前补空格（与 d2l 9.5 一致）"""
    def no_space(char: str, prev_char: str) -> bool:
        return char in set(",.!?") and prev_char != " "

    text = text.replace("\u202f", " ").replace("\xa0", " ").lower()
    out = [
        " " + char if i > 0 and no_space(char, text[i - 1]) else char
        for i, char in enumerate(text)
    ]
    return "".join(out)


def tokenize_nmt(
    text: str, num_examples: Optional[int] = 600
) -> Tuple[List[List[str]], List[List[str]]]:
    """拆分源语言（英语）和目标语言（法语）词元列表"""
    source, target = [], []
    for i, line in enumerate(text.split("\n")):
        if num_examples is not None and i >= num_examples:
            break
        parts = line.split("\t")
        if len(parts) == 2:
            source.append(parts[0].split(" "))
            target.append(parts[1].split(" "))
    return source, target


def truncate_pad(line: List[int], num_steps: int, padding_token: int) -> List[int]:
    """将序列截断或用 <pad> 填充到固定长度 num_steps"""
    if len(line) > num_steps:
        return line[:num_steps]
    return line + [padding_token] * (num_steps - len(line))


def build_array_nmt(
    lines: List[List[str]], vocab: Vocab, num_steps: int
) -> torch.Tensor:
    """词元转索引，末尾追加 <eos> 后截断/填充 -> (num_samples, num_steps)"""
    lines_idx = [vocab[line] + [vocab["<eos>"]] for line in lines]
    padded = [truncate_pad(line, num_steps, vocab["<pad>"]) for line in lines_idx]
    return torch.tensor(padded, dtype=torch.long)


def load_data_nmt(
    batch_size: int, num_steps: int, num_examples: int = 600
) -> Tuple[DataLoader, Vocab, Vocab]:
    """构建 PyTorch DataLoader 和源/目标词表"""
    text = preprocess_nmt(read_data_nmt())
    source, target = tokenize_nmt(text, num_examples)
    src_vocab = Vocab(source, min_freq=2, reserved_tokens=["<pad>", "<bos>", "<eos>"])
    tgt_vocab = Vocab(target, min_freq=2, reserved_tokens=["<pad>", "<bos>", "<eos>"])

    src_array = build_array_nmt(source, src_vocab, num_steps)
    tgt_array = build_array_nmt(target, tgt_vocab, num_steps)
    dataset = TensorDataset(src_array, tgt_array)
    data_iter = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    return data_iter, src_vocab, tgt_vocab


# =====================================================================
# 2. 位置编码与 Transformer 模型（纯 PyTorch API）
# =====================================================================
class PositionalEncoding(nn.Module):
    """正弦余弦位置编码（替代 d2l.PositionalEncoding）"""

    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 1000):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(1, max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)  # (max_len, 1)
        div_term = torch.pow(
            10000.0, torch.arange(0, d_model, 2, dtype=torch.float32) / d_model
        )  # (d_model // 2,)
        pe[0, :, 0::2] = torch.sin(position / div_term)
        pe[0, :, 1::2] = torch.cos(position / div_term)
        # 注册为 buffer：自动随 model.to(device) 迁移，且不参与梯度更新
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch_size, seq_len, d_model)
        x = x + self.pe[:, : x.size(1), :]
        return self.dropout(x)


class Seq2SeqTransformer(nn.Module):
    """基于 PyTorch 官方 nn.Transformer API 的 Seq2Seq 模型"""

    def __init__(
        self,
        src_vocab_size: int,
        tgt_vocab_size: int,
        d_model: int = 32,
        nhead: int = 4,
        num_encoder_layers: int = 2,
        num_decoder_layers: int = 2,
        dim_feedforward: int = 64,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.d_model = d_model
        self.src_embedding = nn.Embedding(src_vocab_size, d_model)
        self.tgt_embedding = nn.Embedding(tgt_vocab_size, d_model)
        self.pos_encoding = PositionalEncoding(d_model, dropout)

        # PyTorch 官方 nn.Transformer 内部已封装：
        # 多头注意力 + 前馈网络 + 残差连接与层规范化 + 编码器/解码器堆叠
        self.transformer = nn.Transformer(
            d_model=d_model,
            nhead=nhead,
            num_encoder_layers=num_encoder_layers,
            num_decoder_layers=num_decoder_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="relu",
            batch_first=True,  # (batch_size, seq_len, d_model)
            norm_first=False,  # Post-LN，与 d2l 的 AddNorm 一致
        )
        self.generator = nn.Linear(d_model, tgt_vocab_size)
        self._init_parameters()

    def _init_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    @staticmethod
    def generate_causal_mask(seq_len: int, device: torch.device) -> torch.Tensor:
        """上三角布尔因果掩码：True 表示屏蔽未来位置"""
        return torch.triu(
            torch.ones((seq_len, seq_len), dtype=torch.bool, device=device),
            diagonal=1,
        )

    def encode(
        self, src: torch.Tensor, src_key_padding_mask: torch.Tensor
    ) -> torch.Tensor:
        # src: (B, S) -> memory: (B, S, d_model)
        src_emb = self.pos_encoding(self.src_embedding(src) * math.sqrt(self.d_model))
        return self.transformer.encoder(
            src_emb, src_key_padding_mask=src_key_padding_mask
        )

    def decode(
        self,
        tgt: torch.Tensor,
        memory: torch.Tensor,
        tgt_mask: torch.Tensor,
        tgt_key_padding_mask: Optional[torch.Tensor] = None,
        memory_key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # tgt: (B, T) -> out: (B, T, d_model)
        tgt_emb = self.pos_encoding(self.tgt_embedding(tgt) * math.sqrt(self.d_model))
        return self.transformer.decoder(
            tgt_emb,
            memory,
            tgt_mask=tgt_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
            memory_key_padding_mask=memory_key_padding_mask,
        )

    def forward(
        self,
        src: torch.Tensor,
        tgt: torch.Tensor,
        src_pad_idx: int,
        tgt_pad_idx: int,
    ) -> torch.Tensor:
        # 1. Padding 掩码（True 表示该位置为 <pad>，计算注意力时被忽略）
        src_key_padding_mask = src == src_pad_idx  # (B, S), bool
        tgt_key_padding_mask = tgt == tgt_pad_idx  # (B, T), bool
        # 2. 因果掩码（与 padding 掩码同为 bool，避免 PyTorch 2.x 类型不匹配警告）
        tgt_mask = self.generate_causal_mask(tgt.size(1), tgt.device)  # (T, T), bool

        # 3. 嵌入缩放 + 位置编码
        src_emb = self.pos_encoding(self.src_embedding(src) * math.sqrt(self.d_model))
        tgt_emb = self.pos_encoding(self.tgt_embedding(tgt) * math.sqrt(self.d_model))

        # 4. 编码器-解码器前向传播（交叉注意力同样需要屏蔽源端 <pad>）
        outs = self.transformer(
            src=src_emb,
            tgt=tgt_emb,
            tgt_mask=tgt_mask,
            src_key_padding_mask=src_key_padding_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
            memory_key_padding_mask=src_key_padding_mask,
        )  # (B, T, d_model)
        return self.generator(outs)  # (B, T, tgt_vocab_size)


# =====================================================================
# 3. 训练、自回归推理与 BLEU 评估（替代 d2l.train_seq2seq / predict_seq2seq / bleu）
# =====================================================================
def train_seq2seq(
    model: Seq2SeqTransformer,
    data_iter: DataLoader,
    lr: float,
    num_epochs: int,
    src_vocab: Vocab,
    tgt_vocab: Vocab,
    device: torch.device,
):
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    # ignore_index 自动忽略 <pad> 位置的损失，直接替代 d2l.MaskedSoftmaxCELoss
    criterion = nn.CrossEntropyLoss(ignore_index=tgt_vocab["<pad>"])

    src_pad_idx = src_vocab["<pad>"]
    tgt_pad_idx = tgt_vocab["<pad>"]
    tgt_bos_idx = tgt_vocab["<bos>"]

    model.train()
    for epoch in range(1, num_epochs + 1):
        total_loss = 0.0
        total_tokens = 0
        for src, tgt in data_iter:
            src, tgt = src.to(device), tgt.to(device)  # (B, num_steps)

            # 强制教学：解码器输入在目标序列前拼 <bos>，去掉末尾 1 位
            bos = torch.full(
                (tgt.size(0), 1), tgt_bos_idx, dtype=torch.long, device=device
            )
            dec_input = torch.cat([bos, tgt[:, :-1]], dim=1)  # (B, num_steps)

            optimizer.zero_grad()
            logits = model(src, dec_input, src_pad_idx, tgt_pad_idx)  # (B, num_steps, V_tgt)
            loss = criterion(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            non_pad = (tgt != tgt_pad_idx).sum().item()
            total_loss += loss.item() * non_pad
            total_tokens += non_pad

        if epoch % 20 == 0 or epoch == 1:
            print(
                f"epoch {epoch:3d}/{num_epochs}, token loss {total_loss / total_tokens:.4f}"
            )


@torch.no_grad()
def predict_seq2seq(
    model: Seq2SeqTransformer,
    src_sentence: str,
    src_vocab: Vocab,
    tgt_vocab: Vocab,
    num_steps: int,
    device: torch.device,
) -> str:
    """贪心自回归解码"""
    model.eval()
    src_tokens = src_vocab[preprocess_nmt(src_sentence).split()] + [src_vocab["<eos>"]]
    src_tokens = truncate_pad(src_tokens, num_steps, src_vocab["<pad>"])
    src = torch.tensor([src_tokens], dtype=torch.long, device=device)  # (1, num_steps)
    src_key_padding_mask = src == src_vocab["<pad>"]  # (1, num_steps)

    # 源序列只需编码一次
    memory = model.encode(src, src_key_padding_mask)  # (1, num_steps, d_model)

    # 解码器从 [<bos>] 开始逐步生成，每次取最后时间步的预测词元
    dec_input = torch.tensor([[tgt_vocab["<bos>"]]], dtype=torch.long, device=device)  # (1, 1)
    output_ids: List[int] = []
    for _ in range(num_steps):
        tgt_mask = model.generate_causal_mask(dec_input.size(1), device)  # (t, t)
        out = model.decode(
            dec_input,
            memory,
            tgt_mask=tgt_mask,
            memory_key_padding_mask=src_key_padding_mask,
        )  # (1, t, d_model)
        logits = model.generator(out[:, -1, :])  # (1, V_tgt)
        next_token_id = logits.argmax(dim=-1).item()
        if next_token_id == tgt_vocab["<eos>"]:
            break
        output_ids.append(next_token_id)
        next_tensor = torch.tensor([[next_token_id]], dtype=torch.long, device=device)
        dec_input = torch.cat([dec_input, next_tensor], dim=1)  # (1, t + 1)

    return " ".join(tgt_vocab.to_tokens(output_ids))


def bleu(pred_seq: str, label_seq: str, k: int = 2) -> float:
    """计算 BLEU 评分（与 d2l 9.7 定义一致）"""
    pred_tokens, label_tokens = pred_seq.split(), label_seq.split()
    len_pred, len_label = len(pred_tokens), len(label_tokens)
    if len_pred < k:
        return 0.0
    score = math.exp(min(0.0, 1.0 - len_label / len_pred))
    for n in range(1, k + 1):
        num_matches = 0
        label_subs = collections.defaultdict(int)
        for i in range(len_label - n + 1):
            label_subs[" ".join(label_tokens[i : i + n])] += 1
        for i in range(len_pred - n + 1):
            gram = " ".join(pred_tokens[i : i + n])
            if label_subs[gram] > 0:
                num_matches += 1
                label_subs[gram] -= 1
        score *= math.pow(num_matches / (len_pred - n + 1), math.pow(0.5, n))
    return score


# =====================================================================
# 4. 主流程：与 d2l 10.7.6 完全一致的超参数与测试句
# =====================================================================
if __name__ == "__main__":
    torch.manual_seed(42)

    num_hiddens, num_layers, dropout, batch_size, num_steps = 32, 2, 0.1, 64, 10
    lr, num_epochs = 0.005, 200
    ffn_num_hiddens, num_heads = 64, 4
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_iter, src_vocab, tgt_vocab = load_data_nmt(batch_size, num_steps)

    model = Seq2SeqTransformer(
        src_vocab_size=len(src_vocab),
        tgt_vocab_size=len(tgt_vocab),
        d_model=num_hiddens,
        nhead=num_heads,
        num_encoder_layers=num_layers,
        num_decoder_layers=num_layers,
        dim_feedforward=ffn_num_hiddens,
        dropout=dropout,
    )

    train_seq2seq(model, train_iter, lr, num_epochs, src_vocab, tgt_vocab, device)

    engs = ["go .", "i lost .", "he's calm .", "i'm home ."]
    fras = ["va !", "j'ai perdu .", "il est calme .", "je suis chez moi ."]
    for eng, fra in zip(engs, fras):
        translation = predict_seq2seq(model, eng, src_vocab, tgt_vocab, num_steps, device)
        print(f"{eng} => {translation}, bleu {bleu(translation, fra, k=2):.3f}")