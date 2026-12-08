"""Convert MSD Task01 into nnU-Net v2 format, using OUR patient split.

  * imagesTr / labelsTr : the 387 train+val patients (nnU-Net does its own validation inside)
  * imagesTs            : the 97 test patients (never seen during training)
  * label = whole tumour (all labels > 0 -> 1), the same task as my U-Net
  * each 4D MRI is split into 4 files: _0000 FLAIR, _0001 T1w, _0002 T1gd, _0003 T2w

Usage (on Bouchet):
    python make_nnunet_dataset.py --msd /path/to/Task01_BrainTumour --split split.json --out $nnUNet_raw
"""
import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import nibabel as nib
import numpy as np

DATASET = "Dataset501_BraTSWholeTumor"


def convert(job):
    pid, msd, out, is_test = job
    img = nib.load(str(msd / "imagesTr" / f"{pid}.nii.gz"))
    data = np.asanyarray(img.dataobj)
    img_dir = out / ("imagesTs" if is_test else "imagesTr")
    for c in range(4):
        nib.save(nib.Nifti1Image(np.ascontiguousarray(data[..., c]).astype(np.float32), img.affine),
                 str(img_dir / f"{pid}_{c:04d}.nii.gz"))
    lbl = nib.load(str(msd / "labelsTr" / f"{pid}.nii.gz"))
    wt = (np.asanyarray(lbl.dataobj) > 0).astype(np.uint8)
    lbl_dir = out / ("labelsTs" if is_test else "labelsTr")
    nib.save(nib.Nifti1Image(wt, lbl.affine), str(lbl_dir / f"{pid}.nii.gz"))
    return pid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--msd", required=True, type=Path)
    ap.add_argument("--split", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path, help="the nnUNet_raw folder")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    split = json.loads(args.split.read_text())
    train = split["train"] + split["val"]
    test = split["test"]
    out = args.out / DATASET
    for d in ("imagesTr", "labelsTr", "imagesTs", "labelsTs"):
        (out / d).mkdir(parents=True, exist_ok=True)

    jobs = [(p, args.msd, out, False) for p in train] + [(p, args.msd, out, True) for p in test]
    with Pool(args.workers) as pool:
        for n, pid in enumerate(pool.imap_unordered(convert, jobs), 1):
            if n % 50 == 0 or n == len(jobs):
                print(f"{n}/{len(jobs)} converted", flush=True)

    (out / "dataset.json").write_text(json.dumps({
        "channel_names": {"0": "FLAIR", "1": "T1w", "2": "T1gd", "3": "T2w"},
        "labels": {"background": 0, "whole_tumor": 1},
        "numTraining": len(train),
        "file_ending": ".nii.gz",
        "description": "MSD Task01 BraTS, whole tumour, train+val patients of my split",
    }, indent=2))
    print(f"done: {len(train)} training cases, {len(test)} test cases -> {out}")


if __name__ == "__main__":
    main()
