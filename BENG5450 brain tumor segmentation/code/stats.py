"""Paired statistics between methods, on the same 97 test patients.

Every evaluation script writes results/<run>/test_metrics.csv with one row per test slice
(pid, i, z, tumor_px, dice, hd95, empty_pred). Here the slice Dice values are averaged per
patient, and two methods are compared with
  * the mean per-patient difference and a bootstrap 95% confidence interval (10,000 resamples
    of the 97 patients, fixed seed),
  * how many patients improved,
  * the paired Wilcoxon signed-rank test (two-sided).

    python code/stats.py                       # all comparisons used in the report
    python code/stats.py unet_baseline nnunet_3d_250epochs   # one pair: reference, method
"""
import csv
import sys
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"

# (reference run, compared run) pairs reported in the paper
PAIRS = [
    ("unet_baseline", "nnunet_nnUNetTrainer_100epochs"),       # nnU-Net 2D, 100 epochs
    ("unet_baseline", "nnunet_nnUNetTrainer_save10"),          # nnU-Net 2D, 1000 epochs
    ("nnunet_nnUNetTrainer_100epochs", "nnunet_nnUNetTrainer_save10"),
    ("unet_baseline", "nnunet_3d_250epochs"),
    ("nnunet_nnUNetTrainer_save10", "nnunet_3d_250epochs"),
    ("unet_baseline", "unet_abl_dice"),                        # ablation: Dice loss only
    ("unet_baseline", "unet_abl_noaug"),                       # ablation: no augmentation
    ("medsam_flair", "medsam_flair_multibox"),                 # one box -> one box per part
    ("unet_baseline", "medsam_flair_multibox"),
    ("medsam_flair_multibox", "nnunet_3d_250epochs"),
    ("unet_baseline", "medsam_flair_multibox_j5"),             # boxes with +-5 px error
]


def per_patient_dice(run):
    dice = {}
    with open(RESULTS / run / "test_metrics.csv") as f:
        for r in csv.DictReader(f):
            dice.setdefault(r["pid"], []).append(float(r["dice"]))
    return {pid: float(np.mean(v)) for pid, v in dice.items()}


def compare(ref, new, n_boot=10000, seed=0):
    a, b = per_patient_dice(ref), per_patient_dice(new)
    pids = sorted(a)
    assert pids == sorted(b), "both runs must cover the same test patients"
    d = np.array([b[p] - a[p] for p in pids])
    rng = np.random.default_rng(seed)
    boot = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    p = wilcoxon(d).pvalue
    print(f"{new:32s} vs {ref:32s}  diff {d.mean():+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]  "
          f"better in {(d > 0).sum()}/{len(d)}  Wilcoxon p = {p:.2g}")


if __name__ == "__main__":
    pairs = [tuple(sys.argv[1:3])] if len(sys.argv) == 3 else PAIRS
    for ref, new in pairs:
        compare(ref, new)
