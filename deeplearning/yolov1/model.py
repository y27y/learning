"""
YOLOv1 网络结构定义 (PyTorch)
对应论文: You Only Look Once: Unified, Real-Time Object Detection (CVPR 2016)

默认通道布局约定 (每个网格输出 B*5 + C 维, 默认 S=7, B=2, C=20 -> 30 维):
    [0:5]   -> 第 1 个边界框 (x1, y1, w1, h1, conf1)
    [5:10]  -> 第 2 个边界框 (x2, y2, w2, h2, conf2)
    [10:30] -> 20 个类别的条件概率 P(Class_k | Object)
"""

import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# YOLOv1 原论文 Figure 3 的 24 层卷积配置表
# 元素格式说明:
#   - tuple: (kernel_size, out_channels, stride, padding) -> 单个卷积层
#   - "M"  : 2x2, stride=2 的最大池化层 (空间尺寸减半)
#   - list : [conv1, conv2, ..., repeat_times] -> 重复执行若干次的卷积块
# ---------------------------------------------------------------------------
ARCHITECTURE_CONFIG = [
    # Stage 1: (3, 448, 448) -> Conv(7x7, s=2) -> (64, 224, 224) -> MaxPool -> (64, 112, 112)
    (7, 64, 2, 3),
    "M",
    # Stage 2: (64, 112, 112) -> Conv(3x3) -> (192, 112, 112) -> MaxPool -> (192, 56, 56)
    (3, 192, 1, 1),
    "M",
    # Stage 3: 4 层卷积 (1x1 降维 + 3x3 提取特征交替) -> MaxPool -> (512, 28, 28)
    (1, 128, 1, 0),
    (3, 256, 1, 1),
    (1, 256, 1, 0),
    (3, 512, 1, 1),
    "M",
    # Stage 4: 4 组 (1x1->256, 3x3->512) + 1x1->512 + 3x3->1024 -> MaxPool -> (1024, 14, 14)
    [(1, 256, 1, 0), (3, 512, 1, 1), 4],
    (1, 512, 1, 0),
    (3, 1024, 1, 1),
    "M",
    # Stage 5: 2 组 (1x1->512, 3x3->1024) + 3x3->1024 + 3x3(s=2)->1024 -> (1024, 7, 7)
    [(1, 512, 1, 0), (3, 1024, 1, 1), 2],
    (3, 1024, 1, 1),
    (3, 1024, 2, 1),
    # Stage 6: 2 层 3x3 卷积，保持 (1024, 7, 7)
    (3, 1024, 1, 1),
    (3, 1024, 1, 1),
]


class ConvBlock(nn.Module):
    """基础卷积模块: Conv2d -> (可选 BatchNorm2d) -> LeakyReLU(0.1)"""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int,
        padding: int,
        use_bn: bool = True,
    ):
        super().__init__()
        # 使用 BatchNorm 时，卷积层自身的偏置项会被 BN 的 beta 参数吸收，因此 bias=False
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            bias=not use_bn,
        )
        # 注: 2016 年 YOLOv1 原论文未使用 BN (从 YOLOv2 才全面引入 BN)，
        # 但现代教学实现默认开启 use_bn=True，可大幅缓解梯度消失/爆炸，便于实际训练。
        self.bn = nn.BatchNorm2d(out_channels) if use_bn else nn.Identity()
        # 原论文明确使用负斜率为 0.1 的 LeakyReLU
        self.act = nn.LeakyReLU(0.1, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class YOLOv1(nn.Module):
    """
    YOLOv1 完整模型: 24 层卷积主干 (Darknet 风格) + 2 层全连接检测头

    参数:
        in_channels: 输入图像通道数，RGB 图像为 3
        S: 网格划分数 (论文默认 7，对应 7x7 网格)
        B: 每个网格预测的边界框个数 (论文默认 2)
        C: 物体类别总数 (PASCAL VOC 默认 20)
        fc_hidden: 第一层全连接的隐藏维度 (论文为 4096；在 CPU 上演示可设为 512 减少内存占用)
        use_bn: 是否在卷积层后添加 BatchNorm2d
        dropout: 全连接层的 Dropout 比例 (论文默认 0.5)
    """

    def __init__(
        self,
        in_channels: int = 3,
        S: int = 7,
        B: int = 2,
        C: int = 20,
        fc_hidden: int = 4096,
        use_bn: bool = True,
        dropout: float = 0.5,
    ):
        super().__init__()
        self.S = S
        self.B = B
        self.C = C
        self.out_dim = B * 5 + C  # 默认 2*5 + 20 = 30

        # 1. 构建 24 层卷积主干，将 (N, 3, 448, 448) 特征提取并下采样 64 倍至 (N, 1024, 7, 7)
        self.backbone = self._build_backbone(in_channels, use_bn)

        # 2. 构建 2 层全连接检测头:
        #    Flatten: (N, 1024, 7, 7) -> (N, 50176)
        #    Linear1: (N, 50176) -> (N, fc_hidden)   [注意: fc_hidden=4096 时仅这一层就有约 2.05 亿参数]
        #    Linear2: (N, fc_hidden) -> (N, S*S*(B*5+C)) = (N, 1470)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(1024 * S * S, fc_hidden),
            nn.Dropout(dropout),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Linear(fc_hidden, S * S * self.out_dim),
        )

    def _build_backbone(self, in_channels: int, use_bn: bool) -> nn.Sequential:
        """按 ARCHITECTURE_CONFIG 解析并顺序拼接 24 层卷积与 4 层最大池化"""
        layers = []
        curr_c = in_channels

        for block in ARCHITECTURE_CONFIG:
            if isinstance(block, tuple):
                k, out_c, s, p = block
                layers.append(ConvBlock(curr_c, out_c, k, s, p, use_bn=use_bn))
                curr_c = out_c
            elif block == "M":
                layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
            elif isinstance(block, list):
                # 最后一个元素是重复次数，前面的元素是单个卷积配置
                *convs, num_repeats = block
                for _ in range(num_repeats):
                    for k, out_c, s, p in convs:
                        layers.append(ConvBlock(curr_c, out_c, k, s, p, use_bn=use_bn))
                        curr_c = out_c

        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor, verbose: bool = False) -> torch.Tensor:
        """
        前向传播:
            输入 x: (N, 3, 448, 448)
            输出 out: (N, S, S, B*5 + C)，默认 (N, 7, 7, 30)
        """
        if verbose:
            print(f"[Input]    shape = {tuple(x.shape)}")
            feat = x
            conv_idx = 0
            for layer in self.backbone:
                feat = layer(feat)
                if isinstance(layer, ConvBlock):
                    conv_idx += 1
                    # 仅打印关键下采样节点或最后几层，保持输出清晰
                    if conv_idx in (1, 2, 6, 16, 22, 24):
                        print(f"[Conv {conv_idx:02d}]  shape = {tuple(feat.shape)}")
                elif isinstance(layer, nn.MaxPool2d):
                    print(f"[MaxPool]  shape = {tuple(feat.shape)}")
        else:
            feat = self.backbone(x)

        # 全连接头输出 (N, S*S*(B*5+C))，再还原为空间网格形式 (N, S, S, B*5+C)
        # 注: 原论文输出层采用线性激活 (未强制接 sigmoid/softmax)，直接用 MSE 拟合目标值
        flat_out = self.head(feat)
        out = flat_out.reshape(-1, self.S, self.S, self.out_dim)

        if verbose:
            print(f"[FC Flat]  shape = {tuple(flat_out.shape)}")
            print(f"[Output]   shape = {tuple(out.shape)}")
        return out


if __name__ == "__main__":
    # 独立测试模型前向传播与张量形状变化
    model = YOLOv1(S=7, B=2, C=20, fc_hidden=512)
    dummy_img = torch.randn(2, 3, 448, 448)
    pred = model(dummy_img, verbose=True)
    assert pred.shape == (2, 7, 7, 30), f"期望 (2, 7, 7, 30)，实际 {pred.shape}"
    print("model.py 自检通过！")
