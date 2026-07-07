"""Run detection on fresh (unseen) synthetic images and draw the results.

Usage: python detect.py [num_images]
Writes detection_<i>.png with predicted boxes + labels + confidences.
"""
import sys

import numpy as np
import torch
from PIL import ImageDraw

from dataset import make_sample
from model import TinyYOLO, decode, nms, CLASS_NAMES

COLORS = {0: (255, 80, 80), 1: (80, 255, 120), 2: (100, 160, 255)}


def detect_image(model, img, conf=0.4):
    x = torch.from_numpy(np.asarray(img)).float().permute(2, 0, 1) / 255.0
    with torch.no_grad():
        pred = model(x.unsqueeze(0))[0]
    return nms(decode(pred, conf_thresh=conf))


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    model = TinyYOLO()
    ck = torch.load("tiny_yolo.pt", map_location="cpu")
    model.load_state_dict(ck["model"] if "model" in ck else ck)
    model.eval()

    for i in range(n):
        img, gt = make_sample(seed=10_000 + i)  # seeds unseen in training
        boxes = detect_image(model, img)
        big = img.resize((256, 256))            # upscale for readability
        draw = ImageDraw.Draw(big)
        for x1, y1, x2, y2, score, cls in boxes:
            x1, y1, x2, y2 = [v * 2 for v in (x1, y1, x2, y2)]
            c = COLORS[cls]
            draw.rectangle([x1, y1, x2, y2], outline=c, width=2)
            draw.text((x1 + 2, max(0, y1 - 12)),
                      f"{CLASS_NAMES[cls]} {score:.2f}", fill=c)
        big.save(f"detection_{i}.png")
        gt_names = [CLASS_NAMES[g[0]] for g in gt]
        det_names = [CLASS_NAMES[b[5]] for b in boxes]
        print(f"img {i}: truth={gt_names}  detected={det_names}")


if __name__ == "__main__":
    main()
