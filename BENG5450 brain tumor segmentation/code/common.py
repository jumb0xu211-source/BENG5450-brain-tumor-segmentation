"""Shared paths, data split and evaluation metrics.

Every method (my U-Net, nnU-Net, MedSAM) is evaluated with the functions in this
file on exactly the same test slices, so the numbers are directly comparable.
"""
import csv
import json
import random
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent          # .../5450 project
RAW = ROOT / "data" / "Task01_BrainTumour"             # MSD Task01 (BraTS 2016/17)
SLICES = ROOT / "data" / "slices"                      # 2D slices made by prepare_data.py
SPLIT_FILE = ROOT / "data" / "split.json"
TEST_INDEX = ROOT / "data" / "test_index.csv"          # the evaluation slices
RESULTS = ROOT / "results"

SEED = 42
MIN_TUMOR_PX = 100   # a test slice is evaluated if its whole-tumor area >= 100 px (= 100 mm^2)
MAX_DIST = float(np.hypot(240, 240))  # HD95 penalty (px) when a method predicts nothing


# ----------------------------------------------------------------------------- split
def make_split(seed=SEED, val_frac=0.10, test_frac=0.20):
    """Patient-level split of the 484 labelled cases (no patient appears in two sets)."""
    with open(RAW / "dataset.json") as f:
        ds = json.load(f)
    ids = sorted(Path(t["image"]).name.replace(".nii.gz", "") for t in ds["training"])
    rng = random.Random(seed)
    rng.shuffle(ids)
    n_test = round(len(ids) * test_frac)
    n_val = round(len(ids) * val_frac)
    split = {
        "test": sorted(ids[:n_test]),
        "val": sorted(ids[n_test:n_test + n_val]),
        "train": sorted(ids[n_test + n_val:]),
    }
    return split


def load_split():
    with open(SPLIT_FILE) as f:
        return json.load(f)


def read_meta(split_name):
    """Rows of data/slices/<split>/meta.csv as dicts: pid, i (row in the patient's array), z, tumor_px."""
    rows = []
    with open(SLICES / split_name / "meta.csv") as f:
        for r in csv.DictReader(f):
            rows.append({"pid": r["pid"], "i": int(r["i"]), "z": int(r["z"]),
                         "tumor_px": int(r["tumor_px"])})
    return rows


def read_test_index():
    """The evaluation slices: test patients, tumor area >= MIN_TUMOR_PX."""
    rows = []
    with open(TEST_INDEX) as f:
        for r in csv.DictReader(f):
            rows.append({"pid": r["pid"], "i": int(r["i"]), "z": int(r["z"]),
                         "tumor_px": int(r["tumor_px"])})
    return rows


def load_patient(split_name, pid, mmap=True):
    d = SLICES / split_name
    mode = "r" if mmap else None
    img = np.load(d / f"{pid}_img.npy", mmap_mode=mode)   # (k, 4, 240, 240) float16
    lbl = np.load(d / f"{pid}_lbl.npy", mmap_mode=mode)   # (k, 240, 240) uint8, labels 0-3
    return img, lbl


# ----------------------------------------------------------------------------- metrics
def dice(pred, gt):
    pred, gt = pred.astype(bool), gt.astype(bool)
    s = pred.sum() + gt.sum()
    if s == 0:
        return 1.0
    return float(2.0 * np.logical_and(pred, gt).sum() / s)


def _surface(m):
    from scipy.ndimage import binary_erosion
    return m & ~binary_erosion(m, structure=np.ones((3, 3), bool), border_value=0)


def hd95(pred, gt):
    """95th-percentile symmetric Hausdorff distance in pixels (= mm, spacing is 1 mm).
    Returns nan if either mask is empty."""
    pred, gt = pred.astype(bool), gt.astype(bool)
    if not pred.any() or not gt.any():
        return float("nan")
    from scipy.ndimage import distance_transform_edt
    sp, sg = _surface(pred), _surface(gt)
    d_to_g = distance_transform_edt(~sg)
    d_to_p = distance_transform_edt(~sp)
    d = np.concatenate([d_to_g[sp], d_to_p[sg]])
    return float(np.percentile(d, 95))


def evaluate(preds, index):
    """preds: (N, 240, 240) bool, same order as `index` (read_test_index()).
    Returns per-slice rows and a summary dict."""
    assert len(preds) == len(index)
    rows = []
    for p, r in zip(preds, index):
        img, lbl = load_patient("test", r["pid"])
        gt = np.asarray(lbl[r["i"]]) > 0
        rows.append({**r, "dice": dice(p, gt), "hd95": hd95(p, gt), "empty_pred": int(not p.any())})
    return rows, summarize(rows)


def summarize(rows):
    d = np.array([r["dice"] for r in rows])
    h = np.array([r["hd95"] for r in rows])
    h_pen = np.where(np.isnan(h), MAX_DIST, h)
    return {
        "n_slices": len(rows),
        "dice_mean": float(d.mean()), "dice_std": float(d.std()), "dice_median": float(np.median(d)),
        "hd95_mean": float(np.nanmean(h)), "hd95_median": float(np.nanmedian(h)),
        "hd95_mean_penalized": float(h_pen.mean()),
        "n_empty_pred": int(sum(r["empty_pred"] for r in rows)),
    }


def save_eval(out_dir, rows, summary, extra=None):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "test_metrics.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    if extra:
        summary = {**summary, **extra}
    with open(out_dir / "test_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    return summary
