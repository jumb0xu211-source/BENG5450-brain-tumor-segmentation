"""Turn the 3D BraTS volumes into normalised 2D axial slices.

For each patient:
  * z-score normalise each of the 4 MRI sequences (FLAIR, T1, T1gd, T2) using brain voxels only;
    background stays 0
  * keep axial slices that contain brain:
      - train / val: every slice with tumour + a random 50% of the tumour-free brain slices
      - test: every brain slice (the evaluation later uses only slices with tumour >= 100 px)
  * save   data/slices/<split>/<pid>_img.npy  (k, 4, 240, 240) float16
           data/slices/<split>/<pid>_lbl.npy  (k, 240, 240)    uint8 (original labels 0-3)
           data/slices/<split>/<pid>.json     slice z-indices and tumour areas
Then `--finalize` writes meta.csv for each split and data/test_index.csv.

The script can be stopped and re-run: finished patients are skipped.

Usage:
    python3.12 code/prepare_data.py            # process all patients
    python3.12 code/prepare_data.py --finalize # (runs automatically at the end of a full pass)
"""
import argparse
import csv
import gzip
import json
import struct
import sys
import time

import numpy as np

from common import RAW, SLICES, SPLIT_FILE, TEST_INDEX, SEED, MIN_TUMOR_PX, make_split, load_split

MIN_BRAIN_PX = 1000      # a slice "contains brain" if >= 1000 non-zero pixels
KEEP_EMPTY_FRAC = 0.5    # fraction of tumour-free brain slices kept for train/val


def read_nifti(path):
    """Load a .nii.gz as a numpy array (nibabel if available, else a minimal NIfTI-1 reader)."""
    try:
        import nibabel as nib
        return np.asanyarray(nib.load(str(path)).dataobj)
    except ImportError:
        with gzip.open(path, "rb") as f:
            raw = f.read()
        dim = struct.unpack("<8h", raw[40:56])
        dt = struct.unpack("<h", raw[70:72])[0]
        vox = int(struct.unpack("<f", raw[108:112])[0])
        slope, inter = struct.unpack("<ff", raw[112:120])
        dtype = {2: np.uint8, 4: np.int16, 8: np.int32, 16: np.float32, 64: np.float64, 512: np.uint16}[dt]
        shape = dim[1:dim[0] + 1]
        a = np.frombuffer(raw, dtype=dtype, offset=vox, count=int(np.prod(shape))).reshape(shape, order="F")
        if slope not in (0.0, 1.0) or inter != 0.0:
            a = a * slope + inter
        return a


def process_patient(pid, split_name, rng):
    out = SLICES / split_name
    if (out / f"{pid}.json").exists():
        return "skip"
    img = read_nifti(RAW / "imagesTr" / f"{pid}.nii.gz").astype(np.float32)   # (240,240,155,4)
    lbl = read_nifti(RAW / "labelsTr" / f"{pid}.nii.gz").astype(np.uint8)     # (240,240,155)
    brain = (img != 0).any(axis=-1)
    for c in range(img.shape[-1]):
        v = img[..., c][brain]
        img[..., c] = np.where(brain, (img[..., c] - v.mean()) / (v.std() + 1e-8), 0.0)

    brain_px = brain.sum(axis=(0, 1))
    tumor_px = (lbl > 0).sum(axis=(0, 1))
    keep = []
    for z in range(img.shape[2]):
        if tumor_px[z] > 0:
            keep.append(z)
        elif brain_px[z] >= MIN_BRAIN_PX:
            if split_name == "test" or rng.random() < KEEP_EMPTY_FRAC:
                keep.append(z)

    x = np.ascontiguousarray(img[:, :, keep, :].transpose(2, 3, 0, 1)).astype(np.float16)  # (k,4,H,W)
    y = np.ascontiguousarray(lbl[:, :, keep].transpose(2, 0, 1))                          # (k,H,W)
    np.save(out / f"{pid}_img.npy", x)
    np.save(out / f"{pid}_lbl.npy", y)
    with open(out / f"{pid}.json", "w") as f:   # written last = "this patient is done"
        json.dump({"z": keep, "tumor_px": [int(tumor_px[z]) for z in keep]}, f)
    return len(keep)


def finalize(split):
    for s, pids in split.items():
        rows = []
        for pid in pids:
            with open(SLICES / s / f"{pid}.json") as f:
                m = json.load(f)
            for i, (z, t) in enumerate(zip(m["z"], m["tumor_px"])):
                rows.append((pid, i, z, t))
        with open(SLICES / s / "meta.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["pid", "i", "z", "tumor_px"])
            w.writerows(rows)
        n_t = sum(1 for r in rows if r[3] > 0)
        print(f"{s:5s}: {len(pids):3d} patients, {len(rows):6d} slices ({n_t} with tumour)")
        if s == "test":
            ev = [r for r in rows if r[3] >= MIN_TUMOR_PX]
            with open(TEST_INDEX, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["pid", "i", "z", "tumor_px"])
                w.writerows(ev)
            print(f"test_index.csv: {len(ev)} evaluation slices (tumour >= {MIN_TUMOR_PX} px)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--finalize", action="store_true", help="only write meta.csv / test_index.csv")
    ap.add_argument("--time-limit", type=float, default=0, help="stop after this many seconds (0 = no limit)")
    args = ap.parse_args()

    if SPLIT_FILE.exists():
        split = load_split()
    else:
        split = make_split()
        SPLIT_FILE.parent.mkdir(parents=True, exist_ok=True)
        with open(SPLIT_FILE, "w") as f:
            json.dump(split, f, indent=1)
    if args.finalize:
        finalize(split)
        return

    t0 = time.time()
    todo = [(s, pid) for s in ("train", "val", "test") for pid in split[s]]
    for s in split:
        (SLICES / s).mkdir(parents=True, exist_ok=True)
    done = 0
    for n, (s, pid) in enumerate(todo):
        rng = np.random.default_rng([SEED, int(pid.split("_")[1])])   # same slices every run
        r = process_patient(pid, s, rng)
        done += 1
        if r != "skip":
            print(f"[{n + 1}/{len(todo)}] {s} {pid}: {r} slices  ({time.time() - t0:.0f}s)", flush=True)
        if args.time_limit and time.time() - t0 > args.time_limit:
            print(f"time limit reached, {len(todo) - done} patients left; re-run to continue")
            sys.exit(0)
    finalize(split)


if __name__ == "__main__":
    main()
