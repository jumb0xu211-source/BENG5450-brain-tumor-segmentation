"""Sanity checks before the long training runs.

    python3.12 code/check_pipeline.py

1. Augmentation check: saves figures/check_augmentation.png (image + label before / after
   augmentation) -> the red label must still sit exactly on the tumour after flip/rotation.
2. Over-fit check: train on only 8 slices for 150 steps. A correct pipeline should reach
   Dice > 0.85 on those 8 slices. If it can't even memorise 8 images, something is broken.
3. Metric check: compares the training Dice with the evaluation Dice from common.py.
"""
import time

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import ROOT, dice
from train_unet import SliceDataset, augment, get_device, make_loss
from unet import UNet


def main():
    torch.manual_seed(0)
    device = get_device()
    ds = SliceDataset("train")
    big = [k for k, r in enumerate(ds.items) if r["tumor_px"] > 1500]
    rng = np.random.default_rng(0)
    pick = rng.choice(big, 8, replace=False)
    x = torch.stack([ds[k][0] for k in pick]).to(device)
    y = torch.stack([ds[k][1] for k in pick]).to(device)
    print(f"device {device} | batch x {tuple(x.shape)} y {tuple(y.shape)} | label values {torch.unique(y).tolist()}")

    # ---------------------------------------------------------------- 1. augmentation figure
    torch.manual_seed(1)
    xa, ya = augment(x.clone(), y.clone())
    fig, axs = plt.subplots(2, 4, figsize=(14, 7))
    for j in range(4):
        for row, (xx, yy, t) in enumerate([(x, y, "original"), (xa, ya, "augmented")]):
            ax = axs[row, j]
            ax.imshow(np.rot90(xx[j, 0].cpu().numpy()), cmap="gray", vmin=-2, vmax=4)
            m = np.rot90(yy[j, 0].cpu().numpy())
            ax.imshow(np.ma.masked_where(m == 0, m), cmap="autumn", alpha=0.45)
            ax.set_title(f"{t} #{j + 1}")
            ax.axis("off")
    fig.suptitle("FLAIR + label (red). The red area must stay on the bright tumour after augmentation.")
    out = ROOT / "figures" / "check_augmentation.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=110, bbox_inches="tight")
    print(f"[1] augmentation figure saved -> {out}")
    print(f"    label pixels before {int(y.sum())} / after {int(ya.sum())} (should be similar, +-20%)")
    print(f"    background still zero after aug: {bool((xa[:, :, :5, :5] == 0).all())}")

    # ---------------------------------------------------------------- 2. over-fit 8 slices
    model = UNet().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = make_loss("dicebce")
    t0 = time.time()
    for step in range(150):
        loss = loss_fn(model(x), y)
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 30 == 0 or step == 149:
            print(f"[2] over-fit step {step + 1:3d}/150  loss {loss.item():.4f}  ({time.time() - t0:.0f}s)", flush=True)
    model.eval()
    with torch.no_grad():
        p = (model(x) > 0).float()
    d_torch = (2 * (p * y).sum((1, 2, 3)) / (p.sum((1, 2, 3)) + y.sum((1, 2, 3)))).cpu().numpy()
    d_np = np.array([dice(p[j, 0].cpu().numpy() > 0, y[j, 0].cpu().numpy() > 0) for j in range(len(p))])
    print(f"[2] over-fit Dice on the 8 slices: mean {d_torch.mean():.3f}  "
          f"-> {'PASS' if d_torch.mean() > 0.85 else 'FAIL (pipeline problem!)'}")
    # ---------------------------------------------------------------- 3. metric agreement
    print(f"[3] Dice training-code vs evaluation-code: {d_torch.mean():.4f} vs {d_np.mean():.4f} "
          f"-> {'PASS' if abs(d_torch.mean() - d_np.mean()) < 1e-3 else 'FAIL'}")


if __name__ == "__main__":
    main()
