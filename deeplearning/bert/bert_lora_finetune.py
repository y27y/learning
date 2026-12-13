"""
BERT + LoRA（Low-Rank Adaptation，低秩适配）手写实现与三种微调方式实测对比。

本脚本复用同目录的 bert_model.py 与 pretrain_and_finetune.py，完成四件事：
1. 从零手写 LoRALinear（冻结原权重 W_0 + 低秩旁路 B @ A + 推理前权重合并 merge_to_linear）；
2. 将 LoRA 注入 BERT 每一层自注意力的 W_q 和 W_v（遵循 LoRA 原论文默认推荐）；
3. 同起点、同数据实测对比三种微调方式的参数量与测试集效果：
   - 全量微调（Full Fine-tuning）
   - 冻结主干（Linear Probing，只训分类头）
   - LoRA 微调（主干冻结，只训 W_q/W_v 的低秩旁路 + 分类头）
4. 验证 LoRA 合并回原线性层前后的输出数值完全一致（证明推理零额外开销）。

运行方式：
    python Attention_is_all_you_need/bert/bert_lora_finetune.py
"""

import math
from pathlib import Path
from typing import Tuple

import torch
from torch import nn
from torch.utils.data import DataLoader

from bert_model import BERTForSequenceClassification, Vocab
from pretrain_and_finetune import (
    FINETUNE_TEST,
    FINETUNE_TRAIN,
    UNLABELED_PARAGRAPHS,
    SentimentDataset,
    evaluate_classifier,
    run_pretraining,
)


# =====================================================================
# 1. 手写 LoRALinear：冻结原线性层 + 并联低秩旁路 B @ A
# =====================================================================
class LoRALinear(nn.Module):
    """
    对一个已有的 nn.Linear 层套上 LoRA 旁路：
        y = W_0 x + b + (alpha / r) * (B @ A) x

    形状对照（设输入维度 d_in，输出维度 d_out，秩 r << min(d_in, d_out)）：
    - base_layer.weight : (d_out, d_in)  [冻结，requires_grad=False]
    - lora_A            : (r, d_in)      [可训练，先将 d_in 降维到 r]
    - lora_B            : (d_out, r)     [可训练，再从 r 升维回 d_out]
    - B @ A             : (d_out, d_in)  [与 W_0 形状完全一致，可无损合并]
    """

    def __init__(self, base_layer: nn.Linear, r: int = 4, alpha: float = 8.0, dropout: float = 0.0):
        super().__init__()
        if r <= 0:
            raise ValueError("LoRA 的秩 r 必须为正整数")

        self.base_layer = base_layer
        self.in_features = base_layer.in_features
        self.out_features = base_layer.out_features
        self.r = r
        self.alpha = alpha
        self.scaling = alpha / r

        # 1. 冻结原预训练权重与偏置（不计算梯度，不更新）
        self.base_layer.weight.requires_grad = False
        if self.base_layer.bias is not None:
            self.base_layer.bias.requires_grad = False

        # 2. 定义两个低秩可训练矩阵 A 和 B
        #    注意：nn.Linear 内部存储权重形状是 (out_features, in_features)
        self.lora_A = nn.Parameter(torch.empty(r, self.in_features))
        self.lora_B = nn.Parameter(torch.zeros(self.out_features, r))
        self.lora_dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        # 3. 经典初始化：A 用 Kaiming 均匀分布，B 严格全 0
        #    保证训练第 0 步时 B @ A == 0，模型输出与原预训练模型完全一致
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 原路计算（冻结主干）: (..., d_in) -> (..., d_out)
        base_out = self.base_layer(x)

        # 低秩旁路计算（注意不要先算 B @ A 变成大矩阵，而是先乘 A.T 降到 r 维再乘 B.T，更省算力）:
        # (..., d_in) @ (d_in, r) -> (..., r) @ (r, d_out) -> (..., d_out)
        lora_x = self.lora_dropout(x)
        lora_out = (lora_x @ self.lora_A.T) @ self.lora_B.T * self.scaling

        return base_out + lora_out

    @torch.no_grad()
    def merge_to_linear(self) -> nn.Linear:
        """
        推理部署前，将低秩旁路合并回原线性层权重：W_merged = W_0 + (alpha / r) * (B @ A)。
        合并后退化回一个普通 nn.Linear，推理时零额外计算和显存开销。
        """
        merged = nn.Linear(
            self.in_features,
            self.out_features,
            bias=self.base_layer.bias is not None,
            device=self.base_layer.weight.device,
            dtype=self.base_layer.weight.dtype,
        )
        # (d_out, r) @ (r, d_in) -> (d_out, d_in)，与 base_layer.weight 形状严格一致
        delta_w = (self.lora_B @ self.lora_A) * self.scaling
        merged.weight.copy_(self.base_layer.weight + delta_w)
        if self.base_layer.bias is not None:
            merged.bias.copy_(self.base_layer.bias)
        return merged


# =====================================================================
# 2. 将 LoRA 注入 BERT 的注意力层（W_q 与 W_v）与参数统计工具
# =====================================================================
def inject_lora_to_bert(
    model: BERTForSequenceClassification,
    r: int = 4,
    alpha: float = 8.0,
    lora_dropout: float = 0.05,
) -> None:
    """
    1. 冻结 encoder 和 pooler 的全部预训练参数；
    2. 把每一层自注意力中的 W_q、W_v 替换成 LoRALinear；
    3. 保留下游新接的 classifier 可训练（类似 HuggingFace PEFT 的 modules_to_save）。
    """
    for p in model.encoder.parameters():
        p.requires_grad = False
    for p in model.pooler.parameters():
        p.requires_grad = False

    for layer in model.encoder.layers:
        layer.self_attn.W_q = LoRALinear(
            layer.self_attn.W_q, r=r, alpha=alpha, dropout=lora_dropout
        )
        layer.self_attn.W_v = LoRALinear(
            layer.self_attn.W_v, r=r, alpha=alpha, dropout=lora_dropout
        )


def merge_lora_in_bert(model: BERTForSequenceClassification) -> None:
    """将模型中所有 LoRALinear 合并还原为普通 nn.Linear（用于推理部署）"""
    for layer in model.encoder.layers:
        if isinstance(layer.self_attn.W_q, LoRALinear):
            layer.self_attn.W_q = layer.self_attn.W_q.merge_to_linear()
        if isinstance(layer.self_attn.W_v, LoRALinear):
            layer.self_attn.W_v = layer.self_attn.W_v.merge_to_linear()


def count_parameters(model: nn.Module) -> Tuple[int, int]:
    """返回 (可训练参数量, 总参数量)"""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return trainable, total


# =====================================================================
# 3. 统一微调实验函数：对比 Full / Frozen / LoRA 三种模式
# =====================================================================
def run_experiment(
    mode: str,
    vocab: Vocab,
    model_cfg: dict,
    backbone_path: Path,
    device: torch.device,
    num_epochs: int = 45,
    lr: float = 1e-3,
    lora_r: int = 4,
    lora_alpha: float = 8.0,
) -> Tuple[BERTForSequenceClassification, int, int, float, float, float]:
    """
    mode 可选:
      - "full"   : 全量微调（更新 encoder + pooler + classifier）
      - "frozen" : 冻结主干（只更新 classifier）
      - "lora"   : LoRA 微调（冻结主干，只更新 W_q/W_v 的 LoRA 旁路 + classifier）
    """
    torch.manual_seed(123)
    train_ds = SentimentDataset(FINETUNE_TRAIN, vocab, max_seq_len=24)
    train_loader = DataLoader(train_ds, batch_size=4, shuffle=True)

    model = BERTForSequenceClassification(
        vocab_size=len(vocab), num_classes=2, pad_idx=vocab.pad_idx, **model_cfg
    ).to(device)
    model.load_pretrained_backbone(str(backbone_path), map_location=device)

    # 根据模式设置参数冻结与 LoRA 注入
    if mode == "frozen":
        for p in model.encoder.parameters():
            p.requires_grad = False
        for p in model.pooler.parameters():
            p.requires_grad = False
    elif mode == "lora":
        inject_lora_to_bert(model, r=lora_r, alpha=lora_alpha, lora_dropout=0.05)
        model.to(device)  # 确保新创建的 lora_A/lora_B 在目标设备上
    elif mode != "full":
        raise ValueError(f"不支持的微调模式: {mode}")

    # 记录第 0 层原始 W_q 权重快照，验证冻结是否生效
    wq_layer = model.encoder.layers[0].self_attn.W_q
    base_wq_param = wq_layer.base_layer.weight if isinstance(wq_layer, LoRALinear) else wq_layer.weight
    wq_before = base_wq_param.detach().clone()

    # 只把 requires_grad=True 的参数交给优化器
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.01)
    criterion = nn.CrossEntropyLoss()

    for _ in range(num_epochs):
        model.train()
        for tokens, segments, labels in train_loader:
            tokens, segments, labels = tokens.to(device), segments.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(tokens, segments)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

    wq_base_delta = (base_wq_param.detach() - wq_before).norm().item()
    train_acc = evaluate_classifier(model, FINETUNE_TRAIN, vocab, device)
    test_acc = evaluate_classifier(model, FINETUNE_TEST, vocab, device)
    trainable_cnt, total_cnt = count_parameters(model)
    return model, trainable_cnt, total_cnt, wq_base_delta, train_acc, test_acc


# =====================================================================
# 4. 主流程：实测对比三种微调方式 + 验证 LoRA 权重无损合并
# =====================================================================
if __name__ == "__main__":
    torch.manual_seed(42)

    all_unlabeled_lines = [sent.split() for para in UNLABELED_PARAGRAPHS for sent in para]
    vocab = Vocab(all_unlabeled_lines, min_freq=1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 必须与 pretrain_and_finetune.py 生成的预训练主干超参数保持完全一致
    model_cfg = dict(
        d_model=48,
        num_heads=4,
        ffn_hidden=96,
        num_layers=2,
        max_len=64,
        dropout=0.1,
    )
    backbone_ckpt = Path(__file__).resolve().parent / "bert_pretrained_backbone.pt"
    if not backbone_ckpt.exists():
        print("未找到预训练权重文件，先自动执行阶段一预训练...\n")
        run_pretraining(
            vocab=vocab,
            model_cfg=model_cfg,
            save_path=backbone_ckpt,
            device=device,
            num_epochs=180,
            batch_size=32,
            lr=3e-3,
        )

    print("=" * 78)
    print("BERT 三种微调方式对比（同一预训练起点、8 条训练句 -> 12 条未见词测试句）")
    print("=" * 78)

    # 注意：全量微调用较小 lr(8e-4) 防止破坏主干；LoRA 和冻结主干因只训小矩阵，通常可配稍大 lr(3e-3)
    configs = [
        ("full", "全量微调 (Full Fine-tune)", 8e-4),
        ("frozen", "冻结主干 (Frozen Backbone)", 3e-3),
        ("lora", "LoRA 微调 (W_q/W_v, r=4)", 3e-3),
    ]

    lora_model = None
    for mode, name, lr in configs:
        model, trainable_cnt, total_cnt, wq_delta, train_acc, test_acc = run_experiment(
            mode=mode,
            vocab=vocab,
            model_cfg=model_cfg,
            backbone_path=backbone_ckpt,
            device=device,
            num_epochs=45,
            lr=lr,
            lora_r=4,
            lora_alpha=8.0,
        )
        ratio = 100.0 * trainable_cnt / total_cnt
        print(
            f"  {name:<28s} | 可训参数: {trainable_cnt:6d}/{total_cnt:<6d} ({ratio:5.2f}%) "
            f"| W_q原权重变化: {wq_delta:.4f} | train: {train_acc:6.2%} | test: {test_acc:6.2%}"
        )
        if mode == "lora":
            lora_model = model

    # ---- 验证 LoRA 合并回普通 nn.Linear 后，前向输出在数值上完全等价 ----
    print("\n" + "=" * 78)
    print("验证 LoRA 合并（merge_to_linear）：合并前后推理输出数值一致性检查")
    print("=" * 78)
    assert lora_model is not None
    lora_model.eval()
    sample_ds = SentimentDataset(FINETUNE_TEST[:4], vocab, max_seq_len=24)
    sample_tokens = torch.stack([sample_ds[i][0] for i in range(4)]).to(device)
    sample_segs = torch.stack([sample_ds[i][1] for i in range(4)]).to(device)

    with torch.no_grad():
        logits_before_merge = lora_model(sample_tokens, sample_segs)
    params_before_merge = sum(p.numel() for p in lora_model.parameters())

    # 将所有 LoRALinear 合并为普通 nn.Linear
    merge_lora_in_bert(lora_model)
    params_after_merge = sum(p.numel() for p in lora_model.parameters())

    with torch.no_grad():
        logits_after_merge = lora_model(sample_tokens, sample_segs)

    max_diff = (logits_before_merge - logits_after_merge).abs().max().item()
    print(f"  合并前总参数量: {params_before_merge} (含 LoRA 旁路 A、B)")
    print(f"  合并后总参数量: {params_after_merge} (还原为纯 nn.Linear，零额外推理开销)")
    print(f"  合并前后 logits 最大绝对误差: {max_diff:.2e} (数值等价)")
