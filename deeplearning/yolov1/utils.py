"""
YOLOv1 几何工具与后处理模块:
    1. compute_iou: 批量计算边界框交并比 (IoU)
    2. cell_boxes_to_image_boxes: 网格局部坐标 -> 整图归一化坐标
    3. decode_predictions: 将 (N, S, S, B*5+C) 张量解码为候选框列表
    4. nms: 按类别执行非极大值抑制 (Non-Maximum Suppression)
"""

import torch


def compute_iou(
    boxes1: torch.Tensor,
    boxes2: torch.Tensor,
    box_format: str = "midpoint",
    eps: float = 1e-6,
) -> torch.Tensor:
    """
    批量计算两组边界框之间的交并比 (Intersection over Union, IoU)。
    支持广播，例如 boxes1 形状 (..., 4)，boxes2 形状 (..., 4)，返回形状 (..., 1)。

    参数:
        boxes1, boxes2: 最后一维为 4 的边界框张量
        box_format:
            - "midpoint": (cx, cy, w, h) 中心点 + 宽高格式
            - "corners" : (x1, y1, x2, y2) 左上角 + 右下角格式
    """
    if box_format == "midpoint":
        # 将中心点格式转换为左上角 (x1, y1) 与右下角 (x2, y2)
        b1_x1 = boxes1[..., 0:1] - boxes1[..., 2:3] / 2.0
        b1_y1 = boxes1[..., 1:2] - boxes1[..., 3:4] / 2.0
        b1_x2 = boxes1[..., 0:1] + boxes1[..., 2:3] / 2.0
        b1_y2 = boxes1[..., 1:2] + boxes1[..., 3:4] / 2.0

        b2_x1 = boxes2[..., 0:1] - boxes2[..., 2:3] / 2.0
        b2_y1 = boxes2[..., 1:2] - boxes2[..., 3:4] / 2.0
        b2_x2 = boxes2[..., 0:1] + boxes2[..., 2:3] / 2.0
        b2_y2 = boxes2[..., 1:2] + boxes2[..., 3:4] / 2.0
    elif box_format == "corners":
        b1_x1, b1_y1, b1_x2, b1_y2 = (
            boxes1[..., 0:1],
            boxes1[..., 1:2],
            boxes1[..., 2:3],
            boxes1[..., 3:4],
        )
        b2_x1, b2_y1, b2_x2, b2_y2 = (
            boxes2[..., 0:1],
            boxes2[..., 1:2],
            boxes2[..., 2:3],
            boxes2[..., 3:4],
        )
    else:
        raise ValueError(f"不支持的 box_format: {box_format}")

    # 1. 计算交集矩形的左上角与右下角坐标
    inter_x1 = torch.maximum(b1_x1, b2_x1)
    inter_y1 = torch.maximum(b1_y1, b2_y1)
    inter_x2 = torch.minimum(b1_x2, b2_x2)
    inter_y2 = torch.minimum(b1_y2, b2_y2)

    # 若两框不相交，(inter_x2 - inter_x1) 会为负，必须 clamp(min=0) 截断为 0
    inter_w = (inter_x2 - inter_x1).clamp(min=0.0)
    inter_h = (inter_y2 - inter_y1).clamp(min=0.0)
    inter_area = inter_w * inter_h

    # 2. 计算各自面积 (用 abs 防止训练初期预测出负宽高导致面积为负)
    area1 = (b1_x2 - b1_x1).abs() * (b1_y2 - b1_y1).abs()
    area2 = (b2_x2 - b2_x1).abs() * (b2_y2 - b2_y1).abs()

    # 3. 并集面积 = 面积1 + 面积2 - 交集面积
    union_area = area1 + area2 - inter_area
    return inter_area / (union_area + eps)


def cell_boxes_to_image_boxes(
    boxes_cell: torch.Tensor,
    S: int = 7,
) -> torch.Tensor:
    """
    将网格局部坐标转换为整图归一化坐标 [0, 1]。

    输入 boxes_cell: (N, S, S, B, 4)
        其中 (x_cell, y_cell) 是相对于当前网格左上角的偏移 [0, 1]，
        而 (w, h) 本身就已经是相对于整张图像宽高的比例 [0, 1]。
    输出 boxes_img: (N, S, S, B, 4)
        其中 (cx_img, cy_img, w_img, h_img) 全部是相对于整图的归一化坐标。
    """
    device = boxes_cell.device
    # 生成网格列索引 j (x 方向: 0..S-1) 与行索引 i (y 方向: 0..S-1)
    # 注意图像坐标系: 第 1 个空间维是行 (y/height)，第 2 个空间维是列 (x/width)
    grid_y, grid_x = torch.meshgrid(
        torch.arange(S, device=device, dtype=boxes_cell.dtype),
        torch.arange(S, device=device, dtype=boxes_cell.dtype),
        indexing="ij",
    )
    # 扩展维度以便与 (N, S, S, B) 广播: (1, S, S, 1)
    grid_x = grid_x.view(1, S, S, 1)
    grid_y = grid_y.view(1, S, S, 1)

    cx_img = (boxes_cell[..., 0] + grid_x) / S
    cy_img = (boxes_cell[..., 1] + grid_y) / S
    w_img = boxes_cell[..., 2]
    h_img = boxes_cell[..., 3]

    return torch.stack([cx_img, cy_img, w_img, h_img], dim=-1)


def decode_predictions(
    preds: torch.Tensor,
    S: int = 7,
    B: int = 2,
    C: int = 20,
    score_thresh: float = 0.25,
) -> list:
    """
    推理阶段解码: 将网络原始输出 (N, S, S, B*5+C) 转为每张图的候选框列表。

    每个候选框表示为长度为 6 的列表:
        [class_id, score, cx, cy, w, h]
    其中 score = max_k ( P(Class_k | Object) * Confidence )
    """
    N = preds.shape[0]
    # 拆分出 B 个框 (N, S, S, B, 5) 与类别概率 (N, S, S, C)
    box_preds = preds[..., : B * 5].reshape(N, S, S, B, 5)
    cls_probs = preds[..., B * 5 :]  # (N, S, S, C)

    # 网格局部坐标 -> 整图归一化坐标 (N, S, S, B, 4)
    img_xywh = cell_boxes_to_image_boxes(box_preds[..., :4], S=S)
    confs = box_preds[..., 4]  # (N, S, S, B)

    # 对每个网格，找出概率最高的类别及其条件概率: (N, S, S)
    best_cls_prob, best_cls_id = torch.max(cls_probs, dim=-1)

    # 综合类别置信度: P(Class_k | Object) * Confidence -> 形状 (N, S, S, B)
    # 注: 严格按论文应对所有 C 个类别分别乘 conf 产生 S*S*B*C 个得分再过滤；
    # 在单标签目标检测中，先取每个网格最大类别再乘 conf 是常见且高效的等价简化。
    scores = confs * best_cls_prob.unsqueeze(-1)  # (N, S, S, B)
    cls_ids = best_cls_id.unsqueeze(-1).expand_as(scores)  # (N, S, S, B)

    batch_results = []
    for n in range(N):
        # 展平为 S*S*B (= 98) 个候选框
        flat_scores = scores[n].reshape(-1)
        flat_cls = cls_ids[n].reshape(-1)
        flat_boxes = img_xywh[n].reshape(-1, 4)

        # 阈值过滤: 丢弃综合得分低于 score_thresh 的低置信度框
        keep_mask = flat_scores >= score_thresh
        kept_scores = flat_scores[keep_mask]
        kept_cls = flat_cls[keep_mask]
        kept_boxes = flat_boxes[keep_mask]

        img_dets = []
        for cls_id, sc, box in zip(kept_cls, kept_scores, kept_boxes):
            img_dets.append(
                [
                    int(cls_id.item()),
                    float(sc.item()),
                    float(box[0].item()),
                    float(box[1].item()),
                    float(box[2].item()),
                    float(box[3].item()),
                ]
            )
        batch_results.append(img_dets)

    return batch_results


def nms(
    bboxes: list,
    iou_thresh: float = 0.5,
    score_thresh: float = 0.25,
) -> list:
    """
    非极大值抑制 (Non-Maximum Suppression, NMS):
    对单张图像的候选框列表按类别独立去重。

    参数:
        bboxes: 候选框列表，每项为 [class_id, score, cx, cy, w, h]
        iou_thresh: 重叠抑制阈值，IoU 大于此值的同类别低分框将被删除
        score_thresh: 再次保底过滤低于阈值的框
    """
    # 1. 过滤低分框，并按置信度从高到低排序
    candidates = [box for box in bboxes if box[1] >= score_thresh]
    candidates.sort(key=lambda b: b[1], reverse=True)

    kept_boxes = []

    while candidates:
        # 2. 取出当前得分最高的框作为胜者保留
        chosen = candidates.pop(0)
        kept_boxes.append(chosen)

        chosen_tensor = torch.tensor(chosen[2:], dtype=torch.float32)

        # 3. 仅保留: (不同类别) OR (同类别但与胜者 IoU <= iou_thresh) 的框
        remaining = []
        for box in candidates:
            if box[0] != chosen[0]:
                remaining.append(box)
            else:
                box_tensor = torch.tensor(box[2:], dtype=torch.float32)
                iou = compute_iou(chosen_tensor, box_tensor, box_format="midpoint").item()
                if iou <= iou_thresh:
                    remaining.append(box)

        candidates = remaining

    return kept_boxes
