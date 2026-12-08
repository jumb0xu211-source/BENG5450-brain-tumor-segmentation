"""Evaluate a trained U-Net on the shared test slices (data/test_index.csv).

    python3.12 code/eval_unet.py --run baseline

Writes results/unet_<run>/test_metrics.csv, test_summary.json and preds.npy
(packed binary masks, same order as test_index.csv, used later for figures).
"""
import argparse
import json
import time

import numpy as np
import torch

from common import RESULTS, evaluate, load_patient, read_test_index, save_eval
from train_unet import get_device, sync
from unet import UNet


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args()

    device = get_device()
    out = RESULTS / f"unet_{args.run}"
    ck = torch.load(out / "best.pt", map_location=device)
    model = UNet(base=ck.get("base", 32)).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    print(f"loaded {out / 'best.pt'} (epoch {ck['epoch'] + 1}, val dice {ck['val_dice']:.4f}) on {device}")

    index = read_test_index()
    print(f"test slices: {len(index)}")

    def load_batch(rows):
        return np.stack([np.asarray(load_patient("test", r["pid"])[0][r["i"]], dtype=np.float32) for r in rows])

    preds, infer_s = [], 0.0
    with torch.no_grad():
        model(torch.from_numpy(load_batch(index[:4])).to(device))   # warm-up
        sync(device)
        for s in range(0, len(index), args.batch_size):
            x = torch.from_numpy(load_batch(index[s:s + args.batch_size])).to(device)
            sync(device)
            t0 = time.time()                                         # time only the network
            p = model(x) > 0
            sync(device)
            infer_s += time.time() - t0
            preds.append(p[:, 0].cpu().numpy())
    preds = np.concatenate(preds)
    np.save(out / "preds.npy", np.packbits(preds, axis=-1))

    rows, summary = evaluate(preds, index)
    with open(out / "config.json") as f:
        cfg = json.load(f)
    summary = save_eval(out, rows, summary, extra={
        "method": f"U-Net ({args.run})", "n_params": cfg["n_params"],
        "inference_ms_per_slice": 1000 * infer_s / len(index), "device": str(device),
    })
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
