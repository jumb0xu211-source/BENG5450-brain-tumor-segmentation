"""Evaluate nnU-Net predictions on the SAME test slices as my U-Net.

nnU-Net (2d configuration) predicts whole 3D volumes slice by slice. After copying its output
folder from Bouchet to results/nnunet_<trainer>/pred/ (BRATS_xxx.nii.gz + timing.json), run:

    python3.12 code/eval_nnunet.py --trainer nnUNetTrainer_100epochs
    python3.12 code/eval_nnunet.py --trainer nnUNetTrainer
"""
import argparse
import json

import nibabel as nib
import numpy as np

from common import RESULTS, evaluate, read_test_index, save_eval


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trainer", required=True)
    args = ap.parse_args()
    out = RESULTS / f"nnunet_{args.trainer}"
    pred_dir = out / "pred"

    index = read_test_index()
    cache, preds = {}, []
    for r in index:
        if r["pid"] not in cache:
            cache = {r["pid"]: np.asanyarray(nib.load(str(pred_dir / f"{r['pid']}.nii.gz")).dataobj) > 0}
        preds.append(cache[r["pid"]][:, :, r["z"]])       # same orientation as prepare_data.py
    preds = np.stack(preds)
    np.save(out / "preds.npy", np.packbits(preds, axis=-1))

    rows, summary = evaluate(preds, index)
    extra = {"method": f"nnU-Net 2d ({args.trainer})"}
    t = pred_dir / "timing.json"
    if t.exists():
        tm = json.loads(t.read_text())
        n_slices = tm["n_volumes"] * 155
        extra.update({"inference_ms_per_slice": 1000 * tm["total_seconds"] / n_slices,
                      "inference_note": "whole pipeline incl. preprocessing, test-time mirroring, file I/O",
                      "device": tm.get("gpu", "")})
    summary = save_eval(out, rows, summary, extra=extra)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
