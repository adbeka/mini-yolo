# Mini-YOLO — a working YOLO-style object detector from scratch

A minimal but complete single-stage object detector in PyTorch that shares
YOLO's core design:

| YOLO feature | Where it lives here |
|---|---|
| Single forward pass, no region proposals | `model.py` — fully convolutional `TinyYOLO` |
| S×S grid, each cell predicts box + objectness + classes | 8×8 grid, output `(5 + C, 8, 8)` |
| Cell containing object center is "responsible" | `dataset.py` → `labels_to_target()` |
| Multi-part loss (coord / obj / no-obj / class), λ_coord=5, λ_noobj=0.5, √w-√h trick | `loss.py` |
| score = objectness × class probability | `model.py` → `decode()` |
| Confidence threshold + per-class NMS | `model.py` → `nms()` |
| YOLO-format labels `(class, cx, cy, w, h)` normalized | `dataset.py` |

## Files
- `model.py` — architecture (~570k params), decode, IoU, NMS
- `dataset.py` — synthetic dataset: circles/squares/triangles on noisy backgrounds
- `loss.py` — YOLOv1-style loss
- `train.py` — training loop (`python train.py [epochs]`)
- `detect.py` — inference + box drawing (`python detect.py [n_images]`)
- `tiny_yolo.pt` — trained weights from the demo run
- `detection_*.png` — sample detections on unseen images

## Run it
```bash
pip install torch pillow numpy
python train.py 6      # ~ a few minutes on CPU
python detect.py 6     # writes detection_0..5.png
```

## Scaling up to real images
This is YOLOv1-flavored for clarity. To approach modern YOLO (v5/v8):
anchor boxes or anchor-free heads at 3 scales (FPN), CIoU loss, mosaic
augmentation, a deeper backbone (CSPDarknet), and training on COCO-style
datasets. The decode/NMS/loss structure here maps directly onto those.
