"""YOLOv1-style multi-part detection loss.

  L = lambda_coord * MSE(box coords)   [only cells containing an object]
    + BCE(objectness)                  [obj cells weight 1, empty cells 0.5]
    + CE(class)                        [only object cells]
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

LAMBDA_COORD = 5.0
LAMBDA_NOOBJ = 0.5


class YoloLoss(nn.Module):
    def forward(self, pred, target):
        # pred/target: (B, 5+C, S, S)
        obj_mask = target[:, 4] > 0.5                     # (B,S,S)

        # --- box coordinates (only responsible cells) ---
        pred_box = torch.sigmoid(pred[:, 0:4])
        coord_loss = F.mse_loss(
            pred_box.permute(0, 2, 3, 1)[obj_mask],
            target[:, 0:4].permute(0, 2, 3, 1)[obj_mask],
            reduction="sum",
        )
        # sqrt trick from the YOLO paper: penalize small-box errors more
        coord_loss = coord_loss + F.mse_loss(
            pred_box.permute(0, 2, 3, 1)[obj_mask][:, 2:4].clamp(min=1e-6).sqrt(),
            target[:, 0:4].permute(0, 2, 3, 1)[obj_mask][:, 2:4].sqrt(),
            reduction="sum",
        )

        # --- objectness ---
        obj_w = torch.where(obj_mask, 1.0, LAMBDA_NOOBJ)
        obj_loss = (F.binary_cross_entropy_with_logits(
            pred[:, 4], obj_mask.float(), reduction="none") * obj_w).sum()

        # --- classification (only responsible cells) ---
        cls_logits = pred[:, 5:].permute(0, 2, 3, 1)[obj_mask]
        cls_target = target[:, 5:].permute(0, 2, 3, 1)[obj_mask].argmax(1)
        cls_loss = F.cross_entropy(cls_logits, cls_target, reduction="sum") \
            if cls_logits.numel() else torch.tensor(0.0, device=pred.device)

        n = max(obj_mask.sum().item(), 1)
        return (LAMBDA_COORD * coord_loss + obj_loss + cls_loss) / n
