"""Extra checks that the per-slice table cannot show (U-Net vs nnU-Net 2D vs nnU-Net 3D).

1. 3D (per-patient) Dice over ALL stored brain slices of each test patient, tumour or not.
2. False positives: on test slices WITHOUT tumour, how often does a method still predict tumour?
3. Small tumours (1-99 px), which the main table leaves out.
4. A visual side-by-side figure: ground truth / U-Net / nnU-Net 2D / nnU-Net 3D.

MedSAM is not included: it needs a box, so it cannot run on tumour-free slices at all.

    python3.12 code/compare_volume.py
"""
import argparse
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import torch

from common import RESULTS, ROOT, load_split, load_patient, read_meta
from train_unet import get_device
from unet import UNet

NNUNET = {"nnunet2d": ("nnunet_nnUNetTrainer_save10", "nnU-Net 2D"),
          "nnunet3d": ("nnunet_3d_250epochs", "nnU-Net 3D")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--unet-run", default="baseline")
    args = ap.parse_args()

    device = get_device()
    ck = torch.load(RESULTS / f"unet_{args.unet_run}" / "best.pt", map_location=device)
    model = UNet(base=ck.get("base", 32)).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    methods = ["unet"] + list(NNUNET)
    names = {"unet": "U-Net", **{k: v[1] for k, v in NNUNET.items()}}

    meta = read_meta("test")
    by_pid = {}
    for r in meta:
        by_pid.setdefault(r["pid"], []).append(r)

    per_patient, slice_rows, examples = [], [], []
    rng = np.random.default_rng(0)
    for n, pid in enumerate(load_split()["test"]):
        img, lbl = load_patient("test", pid)
        gt = np.asarray(lbl) > 0                                    # (k,240,240)
        x = np.asarray(img, dtype=np.float32)
        zs = [r["z"] for r in by_pid[pid]]
        pred = {}
        with torch.no_grad():
            pred["unet"] = np.concatenate([(model(torch.from_numpy(x[s:s + 32]).to(device)) > 0)[:, 0].cpu().numpy()
                                           for s in range(0, len(x), 32)])
        for k, (folder, _) in NNUNET.items():
            vol = np.asanyarray(nib.load(str(RESULTS / folder / "pred" / f"{pid}.nii.gz")).dataobj) > 0
            pred[k] = np.stack([vol[:, :, z] for z in zs])

        row = {"pid": pid}
        for m in methods:
            s = pred[m].sum() + gt.sum()
            row[f"dice3d_{m}"] = float(1.0 if s == 0 else 2 * (pred[m] & gt).sum() / s)
        per_patient.append(row)
        for j, r in enumerate(by_pid[pid]):
            sr = {"pid": pid, "z": r["z"], "tumor_px": r["tumor_px"]}
            for m in methods:
                sr[f"{m}_px"] = int(pred[m][j].sum())
                sr[f"{m}_inter"] = int((pred[m][j] & gt[j]).sum())
            slice_rows.append(sr)
            if r["tumor_px"] >= 100 and rng.random() < 0.004:
                examples.append((pid, r["z"], x[j, 0], gt[j], [pred[m][j] for m in methods]))
        print(f"[{n + 1}/97] {pid}  3D Dice  " + "  ".join(f"{names[m]} {row[f'dice3d_{m}']:.3f}" for m in methods),
              flush=True)

    out = RESULTS / "compare_volume"
    out.mkdir(exist_ok=True)
    for fname, rows in [("per_patient.csv", per_patient), ("per_slice.csv", slice_rows)]:
        with open(out / fname, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    empty = [r for r in slice_rows if r["tumor_px"] == 0]
    small = [r for r in slice_rows if 0 < r["tumor_px"] < 100]
    s = {}
    for m in methods:
        d = np.array([p[f"dice3d_{m}"] for p in per_patient])
        s[names[m]] = {
            "dice3d_mean": round(float(d.mean()), 4), "dice3d_median": round(float(np.median(d)), 4),
            "tumor_free_slices": len(empty),
            "false_positive_slices(>=10px)": int(sum(r[f"{m}_px"] >= 10 for r in empty)),
            "false_positive_px_total": int(sum(r[f"{m}_px"] for r in empty)),
            "small_tumor_slices(1-99px)": len(small),
            "small_tumor_detected": int(sum(r[f"{m}_inter"] > 0 for r in small)),
        }
    with open(out / "summary.json", "w") as f:
        json.dump(s, f, indent=2)
    print(json.dumps(s, indent=2))

    # ---- figure: 6 examples spread over different patients
    ex = examples[::max(1, len(examples) // 6)][:6]
    cols = ["ground truth"] + [names[m] for m in methods]
    fig, axs = plt.subplots(len(ex), len(cols), figsize=(3 * len(cols), 3 * len(ex)))
    for i, (pid, z, fl, g, ps) in enumerate(ex):
        for j, (m, t) in enumerate(zip([g] + ps, cols)):
            ax = axs[i, j]
            ax.imshow(np.rot90(fl), cmap="gray", vmin=-2, vmax=4)
            ax.imshow(np.ma.masked_where(np.rot90(m) == 0, np.rot90(m)), cmap="autumn", alpha=0.5)
            dsc = "" if j == 0 else f"  Dice {2 * (m & g).sum() / max(m.sum() + g.sum(), 1):.2f}"
            ax.set_title(f"{t}{dsc}", fontsize=10)
            ax.axis("off")
        axs[i, 0].text(-10, 120, f"{pid}\nz={z}", fontsize=8, ha="right", va="center")
    fig.tight_layout()
    (ROOT / "figures").mkdir(exist_ok=True)
    fig.savefig(ROOT / "figures" / "compare_unet_nnunet.png", dpi=120, bbox_inches="tight")
    print("figure -> figures/compare_unet_nnunet.png")


if __name__ == "__main__":
    main()
