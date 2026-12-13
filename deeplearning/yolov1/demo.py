"""
YOLOv1 端到端教学演示脚本 (无需外部数据集，CPU 秒跑):
    演示 1: 将人工标注的物体框编码为 (S, S, 5 + C) 网格标签张量
    演示 2: YOLOv1 24 层卷积 + 2 层全连接前向传播与各阶段张量形状追踪
    演示 3: YoloV1Loss 五项损失计算与反向传播梯度检查
    演示 4: 推理阶段解码 + 非极大值抑制 (NMS) 去重效果演示
"""

import torch

from loss import YoloV1Loss
from model import YOLOv1
from utils import decode_predictions, nms

# PASCAL VOC 20 类名称 (仅用于打印可读结果)
VOC_CLASSES = [
    "aeroplane", "bicycle", "bird", "boat", "bottle",
    "bus", "car", "cat", "chair", "cow",
    "diningtable", "dog", "horse", "motorbike", "person",
    "pottedplant", "sheep", "sofa", "train", "tvmonitor",
]


def encode_targets(
    annotations: list,
    S: int = 7,
    C: int = 20,
) -> torch.Tensor:
    """
    将一张图的 Ground Truth 标注编码为 YOLOv1 的标签张量 (S, S, 5 + C)。

    参数:
        annotations: 列表，每项为 (class_id, cx, cy, w, h)，坐标均已归一化到 [0, 1]
    """
    target = torch.zeros((S, S, 5 + C), dtype=torch.float32)

    for class_id, cx, cy, w, h in annotations:
        # 1. 计算物体中心点落在哪一个网格 (row=i 对应 y, col=j 对应 x)
        grid_x = cx * S
        grid_y = cy * S
        j = min(int(grid_x), S - 1)
        i = min(int(grid_y), S - 1)

        # 2. 计算中心点相对于该网格左上角的偏移量 [0, 1)
        x_cell = grid_x - j
        y_cell = grid_y - i

        # 3. 若该网格尚未分配物体，则写入标签 (YOLOv1 的局限: 同一网格只能负责 1 个物体)
        if target[i, j, 4] == 0:
            target[i, j, 0:4] = torch.tensor([x_cell, y_cell, w, h])
            target[i, j, 4] = 1.0  # obj_flag = 1
            target[i, j, 5 + class_id] = 1.0  # one-hot 类别

    return target


def main():
    torch.manual_seed(42)
    S, B, C = 7, 2, 20

    print("=" * 65)
    print("演示 1: 标签编码 (Ground Truth -> 7x7x25 网格张量)")
    print("=" * 65)
    # 模拟 2 张图片的标注: (class_id, cx, cy, w, h)
    # 图 0: 1 只 dog (类 11) + 1 辆 car (类 6)
    # 图 1: 1 个 person (类 14)
    batch_anns = [
        [(11, 0.36, 0.52, 0.30, 0.42), (6, 0.78, 0.32, 0.25, 0.20)],
        [(14, 0.50, 0.50, 0.22, 0.60)],
    ]
    targets = torch.stack([encode_targets(anns, S=S, C=C) for anns in batch_anns], dim=0)
    print(f"编码后的 targets 形状: {tuple(targets.shape)}")
    # 验证图 0 中 dog (cx=0.36, cy=0.52) 落入哪个网格:
    # 0.36 * 7 = 2.52 -> j=2, x_cell=0.52; 0.52 * 7 = 3.64 -> i=3, y_cell=0.64
    dog_cell = targets[0, 3, 2]
    print(
        f"图 0 dog 落入网格 (i=3, j=2): "
        f"(x_cell, y_cell, w, h) = {[round(v, 3) for v in dog_cell[:4].tolist()]}, "
        f"obj={dog_cell[4].item()}, cls_id={int(torch.argmax(dog_cell[5:]).item())} ({VOC_CLASSES[11]})"
    )

    print("\n" + "=" * 65)
    print("演示 2: YOLOv1 前向传播与张量形状变化")
    print("=" * 65)
    # 注: 为避免 CPU 上占用过多内存，演示使用 fc_hidden=512 (原论文为 4096)
    model = YOLOv1(S=S, B=B, C=C, fc_hidden=512, use_bn=True)
    num_params = sum(p.numel() for p in model.parameters())
    paper_fc1_params = (1024 * 7 * 7) * 4096
    print(f"当前轻量头模型总参数量 (fc_hidden=512): {num_params / 1e6:.2f} M")
    print(f"提示: 原论文 fc_hidden=4096 时，仅第 1 层全连接就有 {paper_fc1_params / 1e6:.2f} M 参数！")

    dummy_imgs = torch.randn(2, 3, 448, 448)
    preds = model(dummy_imgs, verbose=True)

    print("\n" + "=" * 65)
    print("演示 3: 五项组合损失计算与反向传播验证")
    print("=" * 65)
    criterion = YoloV1Loss(S=S, B=B, C=C)
    loss, loss_dict = criterion(preds, targets)
    for k, v in loss_dict.items():
        print(f"  {k:<12s}: {v:.4f}")

    # 验证反向传播无 NaN
    loss.backward()
    grad_norm = model.backbone[0].conv.weight.grad.norm().item()
    print(f"反向传播成功! 首层卷积权重梯度 L2 范数 = {grad_norm:.4f}")

    print("\n" + "=" * 65)
    print("演示 4: 推理阶段解码 + NMS 去除重叠重复框")
    print("=" * 65)
    # 构造一个模拟的"已训练好"的网络输出 (1, 7, 7, 30):
    # 假设图里有一只 dog (类 11)，但相邻两个网格 (3,2) 和 (3,3) 同时框出了它，造成重复框；
    # 另外在 (2,5) 还有一辆 car (类 6)。
    sim_pred = torch.zeros((1, S, S, B * 5 + C))
    # 网格 (3, 2) 的 Box 1 预测 dog，得分最高 (conf=0.92, p_dog=0.95 -> score=0.874)
    sim_pred[0, 3, 2, 0:5] = torch.tensor([0.52, 0.64, 0.30, 0.42, 0.92])
    sim_pred[0, 3, 2, 10 + 11] = 0.95
    # 网格 (3, 3) 的 Box 1 也预测出同一只偏了一点点的 dog (conf=0.75, p_dog=0.90 -> score=0.675)
    sim_pred[0, 3, 3, 0:5] = torch.tensor([0.05, 0.60, 0.31, 0.40, 0.75])
    sim_pred[0, 3, 3, 10 + 11] = 0.90
    # 网格 (2, 5) 的 Box 2 预测 car (conf=0.88, p_car=0.92 -> score=0.810)
    sim_pred[0, 2, 5, 5:10] = torch.tensor([0.46, 0.24, 0.25, 0.20, 0.88])
    sim_pred[0, 2, 5, 10 + 6] = 0.92

    raw_dets = decode_predictions(sim_pred, S=S, B=B, C=C, score_thresh=0.25)[0]
    print(f"阈值过滤后 (NMS 前) 候选框数量: {len(raw_dets)}")
    for d in raw_dets:
        print(f"  [{VOC_CLASSES[d[0]]:<6s}] score={d[1]:.3f}, box(cx,cy,w,h)={[round(x, 3) for x in d[2:]]}")

    final_dets = nms(raw_dets, iou_thresh=0.5, score_thresh=0.25)
    print(f"NMS 去重后最终检测框数量: {len(final_dets)}")
    for d in final_dets:
        print(f"  [{VOC_CLASSES[d[0]]:<6s}] score={d[1]:.3f}, box(cx,cy,w,h)={[round(x, 3) for x in d[2:]]}")


if __name__ == "__main__":
    main()
