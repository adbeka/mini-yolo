"""TinyYOLO — a minimal YOLO-style single-stage object detector.

Same core ideas as YOLO:
  * One forward pass over the whole image (no region proposals).
  * The image is divided into an S x S grid; each cell predicts a box
    (x, y, w, h), an objectness score, and per-class probabilities.
  * Fully convolutional backbone + 1x1 conv detection head.
"""
import torch
import torch.nn as nn

NUM_CLASSES = 3            # circle, square, triangle
CLASS_NAMES = ["circle", "square", "triangle"]
IMG_SIZE = 128
GRID = 8                   # 128 / 16 (4 stride-2 stages) = 8x8 grid


def conv_block(c_in, c_out, stride=1):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, stride=stride, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.LeakyReLU(0.1, inplace=True),
    )


class TinyYOLO(nn.Module):
    """Output tensor: (B, 5 + NUM_CLASSES, GRID, GRID)

    Channels per grid cell:
      0: tx  (sigmoid -> x offset within cell)
      1: ty  (sigmoid -> y offset within cell)
      2: tw  (sigmoid -> box width  as fraction of image)
      3: th  (sigmoid -> box height as fraction of image)
      4: objectness logit
      5..: class logits
    """

    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()
        self.num_classes = num_classes
        self.backbone = nn.Sequential(
            conv_block(3, 16),
            conv_block(16, 32, stride=2),    # 128 -> 64
            conv_block(32, 32),
            conv_block(32, 64, stride=2),    # 64 -> 32
            conv_block(64, 64),
            conv_block(64, 96, stride=2),    # 32 -> 16
            conv_block(96, 96),
            conv_block(96, 128, stride=2),   # 16 -> 8
            conv_block(128, 128),
        )
        self.head = nn.Conv2d(128, 5 + num_classes, 1)

    def forward(self, x):
        return self.head(self.backbone(x))


def decode(pred, conf_thresh=0.4):
    """Convert one raw prediction map (5+C, S, S) into boxes.

    Returns list of (x1, y1, x2, y2, score, class_id) in pixels.
    score = objectness * class probability (same as YOLO).
    """
    C, S, _ = pred.shape[0] - 5, pred.shape[1], pred.shape[2]
    cell = IMG_SIZE / S
    obj = torch.sigmoid(pred[4])
    cls_prob = torch.softmax(pred[5:], dim=0)
    boxes = []
    for gy in range(S):
        for gx in range(S):
            cls_p, cls_id = cls_prob[:, gy, gx].max(0)
            score = (obj[gy, gx] * cls_p).item()
            if score < conf_thresh:
                continue
            cx = (gx + torch.sigmoid(pred[0, gy, gx]).item()) * cell
            cy = (gy + torch.sigmoid(pred[1, gy, gx]).item()) * cell
            w = torch.sigmoid(pred[2, gy, gx]).item() * IMG_SIZE
            h = torch.sigmoid(pred[3, gy, gx]).item() * IMG_SIZE
            boxes.append((cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2,
                          score, int(cls_id)))
    return boxes


def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (area_a + area_b - inter + 1e-9)


def nms(boxes, iou_thresh=0.45):
    """Per-class non-maximum suppression, like YOLO post-processing."""
    keep = []
    boxes = sorted(boxes, key=lambda b: b[4], reverse=True)
    while boxes:
        best = boxes.pop(0)
        keep.append(best)
        boxes = [b for b in boxes
                 if b[5] != best[5] or iou(b, best) < iou_thresh]
    return keep
