"""Synthetic detection dataset: random shapes on noisy backgrounds.

Each sample: 128x128 RGB image with 1-3 shapes (circle / square / triangle),
labels as (class_id, cx, cy, w, h) normalized to [0,1] — same label format
as YOLO's txt annotations.
"""
import math
import random

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.utils.data import Dataset

from model import IMG_SIZE, GRID, NUM_CLASSES


def random_color(bright=True):
    lo = 120 if bright else 0
    return tuple(random.randint(lo, 255) for _ in range(3))


def make_sample(seed=None):
    rng = random.Random(seed)
    bg = tuple(rng.randint(0, 90) for _ in range(3))
    img = Image.new("RGB", (IMG_SIZE, IMG_SIZE), bg)
    draw = ImageDraw.Draw(img)
    labels = []
    for _ in range(rng.randint(1, 3)):
        size = rng.randint(20, 48)
        cx = rng.randint(size // 2 + 2, IMG_SIZE - size // 2 - 2)
        cy = rng.randint(size // 2 + 2, IMG_SIZE - size // 2 - 2)
        # avoid heavy overlap with existing shapes
        if any(abs(cx - l[1] * IMG_SIZE) < 30 and abs(cy - l[2] * IMG_SIZE) < 30
               for l in labels):
            continue
        color = tuple(rng.randint(120, 255) for _ in range(3))
        cls = rng.randint(0, NUM_CLASSES - 1)
        x1, y1 = cx - size // 2, cy - size // 2
        x2, y2 = cx + size // 2, cy + size // 2
        if cls == 0:
            draw.ellipse([x1, y1, x2, y2], fill=color)
        elif cls == 1:
            draw.rectangle([x1, y1, x2, y2], fill=color)
        else:
            draw.polygon([(cx, y1), (x1, y2), (x2, y2)], fill=color)
        labels.append((cls, cx / IMG_SIZE, cy / IMG_SIZE,
                       size / IMG_SIZE, size / IMG_SIZE))
    # mild noise
    arr = np.asarray(img, dtype=np.int16)
    arr = np.clip(arr + np.random.randint(-12, 13, arr.shape), 0, 255)
    return Image.fromarray(arr.astype(np.uint8)), labels


def labels_to_target(labels):
    """Build the (5+C, S, S) training target — YOLOv1-style assignment:
    the grid cell containing the object's center is responsible for it."""
    t = torch.zeros(5 + NUM_CLASSES, GRID, GRID)
    for cls, cx, cy, w, h in labels:
        gx, gy = min(int(cx * GRID), GRID - 1), min(int(cy * GRID), GRID - 1)
        t[0, gy, gx] = cx * GRID - gx       # x offset in cell
        t[1, gy, gx] = cy * GRID - gy       # y offset in cell
        t[2, gy, gx] = w                    # width  (fraction of image)
        t[3, gy, gx] = h                    # height (fraction of image)
        t[4, gy, gx] = 1.0                  # objectness
        t[5 + cls, gy, gx] = 1.0            # one-hot class
    return t


class ShapesDataset(Dataset):
    def __init__(self, length=2000, seed_base=0):
        self.length = length
        self.seed_base = seed_base

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        img, labels = make_sample(self.seed_base + idx)
        x = torch.from_numpy(np.asarray(img)).float().permute(2, 0, 1) / 255.0
        return x, labels_to_target(labels)
