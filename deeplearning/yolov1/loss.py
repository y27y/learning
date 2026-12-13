"""
YOLOv1 五项组合损失函数实现 (对应原论文公式 3)

输入约定:
    preds  : (N, S, S, B*5 + C)  -> 每个网格预测 B 个框 (x, y, w, h, conf) + C 个类别概率
    targets: (N, S, S, 5 + C)    -> 每个网格最多负责 1 个真实物体:
                                    [0:4] = (x_cell, y_cell, w_img, h_img)
                                    [4]   = obj_flag (1 表示有物体中心落入该网格，0 表示无)
                                    [5:]  = C 维 one-hot 类别标签
"""

import torch
import torch.nn as nn

from utils import compute_iou


class YoloV1Loss(nn.Module):
    def __init__(
        self,
        S: int = 7,
        B: int = 2,
        C: int = 20,
        lambda_coord: float = 5.0,
        lambda_noobj: float = 0.5,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.S = S
        self.B = B
        self.C = C
        self.lambda_coord = lambda_coord
        self.lambda_noobj = lambda_noobj
        self.eps = eps

    def forward(self, preds: torch.Tensor, targets: torch.Tensor) -> tuple:
        """
        返回:
            total_loss: 标量总损失 (按 batch size N 取平均)
            loss_dict : 各项子损失的数值字典，便于训练监控与教学观察
        """
        N = preds.shape[0]

        # -------------------------------------------------------------------
        # 1. 拆解预测张量与标签张量
        # -------------------------------------------------------------------
        # pred_boxes: (N, S, S, B, 5)  最后一维为 (x, y, w, h, conf)
        pred_boxes = preds[..., : self.B * 5].reshape(N, self.S, self.S, self.B, 5)
        pred_cls = preds[..., self.B * 5 :]  # (N, S, S, C)

        target_box = targets[..., :4]       # (N, S, S, 4)
        obj_mask = targets[..., 4:5]        # (N, S, S, 1)  即论文中的 1_i^{obj}
        target_cls = targets[..., 5:]       # (N, S, S, C)

        # -------------------------------------------------------------------
        # 2. 动态责任分配: 在含物体的网格里，找出与 GT IoU 最大的那个预测框
        # -------------------------------------------------------------------
        # 将 target_box 扩展成 (N, S, S, 1, 4)，与 pred_boxes[..., :4] (N, S, S, B, 4) 广播计算 IoU
        # 注: 在同一网格内计算 IoU 时，(x_cell, y_cell) 都在各自网格坐标系下，
        # 但宽高的单位是整图比例，而 x, y 的单位是 1/S 个整图，严格算 IoU 需统一到同一尺度！
        pred_xy_scaled = pred_boxes[..., :2] / self.S
        pred_wh = pred_boxes[..., 2:4]
        pred_box_same_scale = torch.cat([pred_xy_scaled, pred_wh], dim=-1)  # (N, S, S, B, 4)

        tgt_xy_scaled = target_box[..., :2] / self.S
        tgt_wh = target_box[..., 2:4]
        tgt_box_same_scale = torch.cat([tgt_xy_scaled, tgt_wh], dim=-1).unsqueeze(3)  # (N, S, S, 1, 4)

        # 计算 IoU 不需要回传梯度到标签，detach 掉避免把监督目标本身当可导图
        with torch.no_grad():
            ious = compute_iou(
                pred_box_same_scale, tgt_box_same_scale, box_format="midpoint"
            ).squeeze(-1)  # (N, S, S, B)

            # 对每个网格选出 IoU 最大的预测框索引 best_b: (N, S, S)
            best_iou, best_b = torch.max(ious, dim=-1)  # 均为 (N, S, S)

            # 构造 one-hot 掩码，标记每个网格中哪个框是"胜者": (N, S, S, B)
            best_box_mask = torch.zeros_like(ious)
            best_box_mask.scatter_(-1, best_b.unsqueeze(-1), 1.0)

        # 论文中的 1_{ij}^{obj}: 网格内有物体 AND 该框是 IoU 最大的胜者 -> (N, S, S, B)
        resp_mask = obj_mask * best_box_mask
        # 论文中的 1_{ij}^{noobj}: 所有不负责预测真实物体的框 (包括背景网格所有框 + 有物体网格的落选框)
        noobj_mask = 1.0 - resp_mask

        # -------------------------------------------------------------------
        # 3. 逐项计算 YOLOv1 的 5 部分 MSE 损失
        # -------------------------------------------------------------------
        # 目标框广播至 (N, S, S, B, 4)，乘上 resp_mask 后只有负责的那个框产生梯度
        tgt_xy = target_box[..., :2].unsqueeze(3)   # (N, S, S, 1, 2)
        tgt_wh_raw = target_box[..., 2:4].unsqueeze(3)  # (N, S, S, 1, 2)

        # (1) 中心坐标 (x, y) 损失
        xy_loss = (
            resp_mask.unsqueeze(-1) * (pred_boxes[..., :2] - tgt_xy) ** 2
        ).sum()

        # (2) 宽高平方根 (sqrt(w), sqrt(h)) 损失
        # 关键防坑点:
        #   a) 训练初期模型可能预测出负的 w/h，直接 torch.sqrt 会产生 NaN；
        #   b) 即使 w=0，sqrt(w) 在 0 点的导数 1/(2*sqrt(0)) = inf 也会导致梯度爆炸。
        # 因此采用 sign(w) * sqrt(|w| + eps) 保持符号和数值稳定。
        pred_wh_sqrt = torch.sign(pred_boxes[..., 2:4]) * torch.sqrt(
            torch.abs(pred_boxes[..., 2:4]) + self.eps
        )
        tgt_wh_sqrt = torch.sqrt(tgt_wh_raw.clamp(min=0.0) + self.eps)

        wh_loss = (
            resp_mask.unsqueeze(-1) * (pred_wh_sqrt - tgt_wh_sqrt) ** 2
        ).sum()

        # (3) 含物体负责框的置信度损失: 目标值是该框与 GT 的实际 IoU (论文: C = P(Obj) * IoU)
        pred_conf = pred_boxes[..., 4]  # (N, S, S, B)
        obj_conf_loss = (resp_mask * (pred_conf - ious.detach()) ** 2).sum()

        # (4) 无物体框的置信度损失: 目标值是 0
        noobj_conf_loss = (noobj_mask * (pred_conf - 0.0) ** 2).sum()

        # (5) 分类损失: 只在含物体的网格 (obj_mask = 1) 上计算 20 类平方误差
        cls_loss = (obj_mask * (pred_cls - target_cls) ** 2).sum()

        # -------------------------------------------------------------------
        # 4. 加权求和并按 batch size 归一化
        # -------------------------------------------------------------------
        total_loss = (
            self.lambda_coord * (xy_loss + wh_loss)
            + obj_conf_loss
            + self.lambda_noobj * noobj_conf_loss
            + cls_loss
        ) / N

        loss_dict = {
            "total": total_loss.item(),
            "xy": (self.lambda_coord * xy_loss / N).item(),
            "wh": (self.lambda_coord * wh_loss / N).item(),
            "obj_conf": (obj_conf_loss / N).item(),
            "noobj_conf": (self.lambda_noobj * noobj_conf_loss / N).item(),
            "cls": (cls_loss / N).item(),
        }
        return total_loss, loss_dict
