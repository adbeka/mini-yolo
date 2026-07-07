"""Train TinyYOLO on the synthetic shapes dataset."""
import os
import sys
import time

import torch
from torch.utils.data import DataLoader

from dataset import ShapesDataset
from loss import YoloLoss
from model import TinyYOLO

EPOCHS = int(sys.argv[1]) if len(sys.argv) > 1 else 6
BATCH = 32
LR = 2e-3
CKPT = "tiny_yolo.pt"


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = TinyYOLO().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    start_ep = 0
    if os.path.exists(CKPT):  # resume support
        ck = torch.load(CKPT, map_location=device)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        start_ep = ck["epoch"]
        print(f"resumed at epoch {start_ep}")
    else:
        torch.manual_seed(0)
        print(f"params: {sum(p.numel() for p in model.parameters()):,}")

    ds = ShapesDataset(length=1600)
    dl = DataLoader(ds, batch_size=BATCH, shuffle=True, num_workers=2)
    crit = YoloLoss()

    for ep in range(start_ep, start_ep + EPOCHS):
        t0, total = time.time(), 0.0
        for x, y in dl:
            x, y = x.to(device), y.to(device)
            loss = crit(model(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()
        print(f"epoch {ep + 1}  loss {total / len(dl):.4f}  "
              f"({time.time() - t0:.1f}s)", flush=True)
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                    "epoch": ep + 1}, CKPT)
    print("saved", CKPT)


if __name__ == "__main__":
    main()
