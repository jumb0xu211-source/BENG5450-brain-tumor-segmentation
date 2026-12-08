"""Train my 2D U-Net for whole-tumour segmentation.

Ablation runs (change one thing at a time from the baseline):
    baseline : --loss dicebce            (Dice + cross-entropy, with augmentation)
    abl_dice : --loss dice               (Dice loss only)
    abl_noaug: --loss dicebce --no-aug   (no data augmentation)

Examples:
    python3.12 code/train_unet.py --run baseline --smoke          # 30-step speed / sanity test
    python3.12 code/train_unet.py --run baseline --loss dicebce
    python3.12 code/train_unet.py --run abl_dice --loss dice
    python3.12 code/train_unet.py --run abl_noaug --loss dicebce --no-aug
    python3.12 code/train_unet.py --run baseline --resume          # continue after an interruption

Outputs go to results/unet_<run>/: best.pt, last.pt, log.csv, config.json
"""
import argparse
import csv
import json
import math
import random
import time
from collections import OrderedDict

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, RandomSampler

from common import RESULTS, SEED, MIN_TUMOR_PX, SLICES, read_meta
from unet import UNet


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def sync(device):
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


# ----------------------------------------------------------------------------- data
class SliceDataset(Dataset):
    """2D slices stored per patient as .npy files; opened lazily with memory-mapping."""
    MAX_OPEN = 64   # keep the number of open files small (macOS limit is 256)

    def __init__(self, split_name):
        self.split = split_name
        self.items = read_meta(split_name)
        self._cache = OrderedDict()

    def _arrays(self, pid):
        if pid in self._cache:
            self._cache.move_to_end(pid)
        else:
            d = SLICES / self.split
            self._cache[pid] = (np.load(d / f"{pid}_img.npy", mmap_mode="r"),
                                np.load(d / f"{pid}_lbl.npy", mmap_mode="r"))
            if len(self._cache) > self.MAX_OPEN:
                self._cache.popitem(last=False)
        return self._cache[pid]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        r = self.items[idx]
        img, lbl = self._arrays(r["pid"])
        x = torch.from_numpy(np.array(img[r["i"]], dtype=np.float32))            # (4,240,240)
        y = torch.from_numpy((np.array(lbl[r["i"]]) > 0).astype(np.float32))[None]  # (1,240,240)
        return x, y


def augment(x, y):
    """Batch augmentation on the GPU: random flip, rotation (+-15 deg), scaling (0.9-1.1),
    and per-channel intensity scale/shift."""
    B, dev = x.shape[0], x.device
    flip = (torch.rand(B, device=dev) < 0.5).view(B, 1, 1, 1)
    x = torch.where(flip, x.flip(-2), x)      # axis -2 = patient left-right (brain is ~symmetric)
    y = torch.where(flip, y.flip(-2), y)

    ang = (torch.rand(B, device=dev) * 2 - 1) * math.radians(15)
    scale = 1 + (torch.rand(B, device=dev) * 2 - 1) * 0.1
    cos, sin = torch.cos(ang) / scale, torch.sin(ang) / scale
    zero = torch.zeros_like(cos)
    theta = torch.stack([torch.stack([cos, -sin, zero], 1), torch.stack([sin, cos, zero], 1)], 1)
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    y = (F.grid_sample(y, grid, mode="bilinear", padding_mode="zeros", align_corners=False) > 0.5).float()

    gain = 1 + (torch.rand(B, x.shape[1], 1, 1, device=dev) * 2 - 1) * 0.1
    shift = (torch.rand(B, x.shape[1], 1, 1, device=dev) * 2 - 1) * 0.1
    brain = (x.abs().sum(1, keepdim=True) > 0).float()        # keep background at 0
    x = (x * gain + shift) * brain
    return x, y


# ----------------------------------------------------------------------------- losses
def soft_dice_loss(logits, y, eps=1.0):
    """Soft Dice computed over the whole batch (so slices without tumour are handled)."""
    p = torch.sigmoid(logits)
    inter = (p * y).sum()
    return 1 - (2 * inter + eps) / (p.sum() + y.sum() + eps)


def make_loss(name):
    if name == "dice":
        return soft_dice_loss
    if name == "dicebce":
        return lambda lo, y: soft_dice_loss(lo, y) + F.binary_cross_entropy_with_logits(lo, y)
    raise ValueError(name)


# ----------------------------------------------------------------------------- validation
@torch.no_grad()
def validate(model, loader, items, device):
    """Mean per-slice Dice on val slices with tumour >= MIN_TUMOR_PX, plus global Dice."""
    model.eval()
    dices, inter_all, sum_all, k = [], 0.0, 0.0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        p = (model(x) > 0).float()
        inter = (p * y).sum((1, 2, 3))
        s = p.sum((1, 2, 3)) + y.sum((1, 2, 3))
        inter_all += inter.sum().item()
        sum_all += s.sum().item()
        d = torch.where(s > 0, 2 * inter / s.clamp(min=1), torch.ones_like(s)).cpu().numpy()
        for j in range(len(d)):
            if items[k + j]["tumor_px"] >= MIN_TUMOR_PX:
                dices.append(float(d[j]))
        k += len(d)
    model.train()
    return float(np.mean(dices)), 2 * inter_all / max(sum_all, 1)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="run name, e.g. baseline / abl_dice / abl_noaug")
    ap.add_argument("--loss", choices=["dice", "dicebce"], default="dicebce")
    ap.add_argument("--no-aug", action="store_true")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--steps-per-epoch", type=int, default=1000)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--base", type=int, default=32, help="channels in the first U-Net level")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="30 training steps + small validation, then stop")
    args = ap.parse_args()

    torch.manual_seed(SEED); np.random.seed(SEED); random.seed(SEED)
    device = get_device()
    out = RESULTS / f"unet_{args.run}"
    out.mkdir(parents=True, exist_ok=True)
    print(f"device: {device} | run: {args.run} | loss: {args.loss} | aug: {not args.no_aug}")

    train_ds, val_ds = SliceDataset("train"), SliceDataset("val")
    if args.smoke:
        args.epochs, args.steps_per_epoch = 1, 30
        val_ds.items = val_ds.items[:256]
    print(f"train slices: {len(train_ds)} | val slices: {len(val_ds)}")
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=args.workers,
                            persistent_workers=args.workers > 0)

    model = UNet(base=args.base).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    total_steps = args.epochs * args.steps_per_epoch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=total_steps, pct_start=0.05)
    loss_fn = make_loss(args.loss)

    start_epoch, best = 0, -1.0
    if args.resume and (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", map_location=device)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        start_epoch, best = ck["epoch"] + 1, ck["best"]
        print(f"resumed from epoch {start_epoch}, best val dice {best:.4f}")
    else:
        with open(out / "config.json", "w") as f:
            json.dump({**vars(args), "n_params": n_params, "device": str(device)}, f, indent=2)
        with open(out / "log.csv", "w", newline="") as f:
            csv.writer(f).writerow(["epoch", "train_loss", "val_dice", "val_global_dice", "epoch_time_s", "lr"])

    for epoch in range(start_epoch, args.epochs):
        g = torch.Generator().manual_seed(SEED + epoch)
        sampler = RandomSampler(train_ds, replacement=True,
                                num_samples=args.steps_per_epoch * args.batch_size, generator=g)
        loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler,
                            num_workers=args.workers, drop_last=True)
        model.train()
        t0, losses = time.time(), []
        for step, (x, y) in enumerate(loader):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            if not args.no_aug:
                x, y = augment(x, y)
            loss = loss_fn(model(x), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            losses.append(loss.item())
            if step == 0:
                t_first = time.time()          # first step includes worker start-up
            steady_s = time.time() - t_first
            if step % 100 == 0 or args.smoke:
                print(f"  epoch {epoch + 1} step {step + 1}/{args.steps_per_epoch} "
                      f"loss {np.mean(losses[-100:]):.4f} ({time.time() - t0:.0f}s)", flush=True)
        sync(device)
        train_time = time.time() - t0
        val_dice, val_gdice = validate(model, val_loader, val_ds.items, device)
        print(f"epoch {epoch + 1}/{args.epochs}: loss {np.mean(losses):.4f} | val dice {val_dice:.4f} "
              f"| global {val_gdice:.4f} | {train_time:.0f}s", flush=True)
        with open(out / "log.csv", "a", newline="") as f:
            csv.writer(f).writerow([epoch + 1, f"{np.mean(losses):.5f}", f"{val_dice:.5f}",
                                    f"{val_gdice:.5f}", f"{train_time:.1f}", f"{sched.get_last_lr()[0]:.2e}"])
        if val_dice > best:
            best = val_dice
            torch.save({"model": model.state_dict(), "epoch": epoch, "val_dice": val_dice,
                        "base": args.base}, out / "best.pt")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "epoch": epoch, "best": best}, out / "last.pt")

    if args.smoke:
        sec_per_step = steady_s / max(args.steps_per_epoch - 1, 1)
        print(f"\nSMOKE TEST OK: {sec_per_step:.2f} s/step -> one full run "
              f"(20 x 1000 steps) would take about {20 * 1000 * sec_per_step / 3600:.1f} h")
    print(f"done. best val dice {best:.4f}  -> {out}")


if __name__ == "__main__":
    main()
