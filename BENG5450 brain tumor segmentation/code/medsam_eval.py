"""MedSAM (Ma et al., Nature Communications 2024) on the shared test slices -- no training.

For every evaluation slice we give MedSAM ONE bounding box around the whole tumour, taken from
the ground truth (+ a small margin), and it returns a mask. Pre-processing follows the official
MedSAM_Inference.py: grey image -> 3 channels -> resize to 1024x1024 (bicubic) -> min-max to [0,1];
the box is rescaled to the 1024 grid; output = sigmoid(low-res logits) upsampled, threshold 0.5.

MedSAM takes a 3-channel image, but we have 4 MRI sequences, so --input chooses what to feed:
    flair : FLAIR repeated 3x (main experiment; whole tumour is most visible on FLAIR)
    t2    : T2 repeated 3x
    t1gd  : T1-contrast repeated 3x
    rgb   : FLAIR, T1gd, T2 as the R, G, B channels

    python3.12 code/medsam_eval.py --input flair --limit 50     # quick test
    python3.12 code/medsam_eval.py --input flair

Needs:  python3.12 -m pip install segment-anything
        models/medsam_vit_b.pth  (official checkpoint, Google Drive link in the MedSAM GitHub README)
"""
import argparse
import json
import time

import numpy as np
import torch
import torch.nn.functional as F

from common import RESULTS, ROOT, evaluate, load_patient, read_test_index, save_eval
from train_unet import get_device, sync

CH = {"flair": [0, 0, 0], "t2": [3, 3, 3], "t1gd": [2, 2, 2], "rgb": [0, 2, 3]}


def load_medsam(ckpt, device):
    from segment_anything import sam_model_registry
    model = sam_model_registry["vit_b"](checkpoint=None)
    try:
        sd = torch.load(ckpt, map_location="cpu", weights_only=True)
    except Exception:
        sd = torch.load(ckpt, map_location="cpu", weights_only=False)
    if isinstance(sd, dict) and "model" in sd and not any(k.startswith("image_encoder") for k in sd):
        sd = sd["model"]
    model.load_state_dict(sd)
    return model.to(device).eval()


def to_uint8(ch, brain):
    """MedSAM MR pre-processing: clip to the 0.5-99.5 percentile of brain voxels, scale to 0-255."""
    v = ch[brain]
    lo, hi = np.percentile(v, 0.5), np.percentile(v, 99.5)
    out = np.clip((ch - lo) / (hi - lo + 1e-8), 0, 1) * 255
    out[~brain] = 0
    return out.astype(np.uint8)


def gt_box(gt, margin):
    rows, cols = np.where(gt)
    H, W = gt.shape
    # box format (x_min, y_min, x_max, y_max) with x = column, y = row
    return np.array([max(cols.min() - margin, 0), max(rows.min() - margin, 0),
                     min(cols.max() + margin, W - 1), min(rows.max() + margin, H - 1)], dtype=np.float32)


def gt_boxes(gt, margin, mode, min_px=10):
    """mode 'one': one box around all tumour pixels.
    mode 'per_component': one box per connected tumour region (regions < min_px are ignored,
    unless that would leave no box at all)."""
    if mode == "one":
        return gt_box(gt, margin)[None]
    from scipy.ndimage import label
    lab, n = label(gt, structure=np.ones((3, 3)))
    boxes = [gt_box(lab == k, margin) for k in range(1, n + 1) if (lab == k).sum() >= min_px]
    return np.stack(boxes) if boxes else gt_box(gt, margin)[None]


@torch.no_grad()
def medsam_predict(model, img3, boxes, device):
    """boxes: (K, 4). The image is encoded once; each box gives one mask; the masks are united."""
    H, W = img3.shape[:2]
    x = torch.from_numpy(img3).float().permute(2, 0, 1)[None]                    # 1,3,H,W (0-255)
    x = F.interpolate(x, size=(1024, 1024), mode="bicubic", align_corners=False).clamp(0, 255).round()
    x = (x - x.min()) / (x.max() - x.min()).clamp(min=1e-8)                    # min-max to [0,1]
    x = x.to(device)
    box1024 = torch.as_tensor(boxes / np.array([W, H, W, H]) * 1024, dtype=torch.float, device=device)[:, None]
    emb = model.image_encoder(x)
    sparse, dense = model.prompt_encoder(points=None, boxes=box1024, masks=None)
    logits, _ = model.mask_decoder(image_embeddings=emb, image_pe=model.prompt_encoder.get_dense_pe(),
                                   sparse_prompt_embeddings=sparse, dense_prompt_embeddings=dense,
                                   multimask_output=False)                     # (K,1,256,256)
    prob = F.interpolate(torch.sigmoid(logits), size=(H, W), mode="bilinear", align_corners=False)
    return (prob[:, 0] > 0.5).any(0).cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", choices=list(CH), default="flair")
    ap.add_argument("--margin", type=int, default=5, help="pixels added around the ground-truth box")
    ap.add_argument("--boxes", choices=["one", "per_component", "brain"], default="one",
                    help="one box around the whole tumour, one box per connected tumour region, "
                         "or one box around the whole brain (no tumour information at all)")
    ap.add_argument("--jitter", type=int, default=0,
                    help="move each box edge by a random amount in [-jitter, +jitter] px "
                         "(simulates an imprecise box drawn by a person)")
    ap.add_argument("--ckpt", default=str(ROOT / "models" / "medsam_vit_b.pth"))
    ap.add_argument("--limit", type=int, default=0, help="only the first N slices (quick test)")
    args = ap.parse_args()

    device = get_device()
    model = load_medsam(args.ckpt, device)
    print(f"MedSAM loaded on {device} | input={args.input} | box margin={args.margin}px | boxes={args.boxes}")

    index = read_test_index()
    if args.limit:
        index = index[:args.limit]
    preds, infer_s, cache, n_boxes = [], 0.0, {}, []
    t_start = time.time()
    for n, r in enumerate(index):
        if r["pid"] not in cache:
            cache = {r["pid"]: load_patient("test", r["pid"])}
        img, lbl = cache[r["pid"]]
        x = np.asarray(img[r["i"]], dtype=np.float32)          # (4,240,240) z-scored
        gt = np.asarray(lbl[r["i"]]) > 0
        brain = (x != 0).any(0)
        img3 = np.stack([to_uint8(x[c], brain) for c in CH[args.input]], axis=-1)
        if args.boxes == "brain":
            boxes = gt_box(brain, 0)[None]
        else:
            boxes = gt_boxes(gt, args.margin, args.boxes)
        if args.jitter:
            rng = np.random.default_rng([42, n])                     # same noise every run
            boxes = boxes + rng.integers(-args.jitter, args.jitter + 1, size=boxes.shape)
            boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, gt.shape[1] - 1)
            boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, gt.shape[0] - 1)
            boxes[:, 2] = np.maximum(boxes[:, 2], boxes[:, 0] + 2)   # keep a valid box
            boxes[:, 3] = np.maximum(boxes[:, 3], boxes[:, 1] + 2)
            boxes = boxes.astype(np.float32)
        n_boxes.append(len(boxes))
        sync(device)
        t0 = time.time()
        preds.append(medsam_predict(model, img3, boxes, device))
        sync(device)
        if n > 0:                                              # skip warm-up in timing
            infer_s += time.time() - t0
        if n % 500 == 0:
            print(f"  {n + 1}/{len(index)} slices ({time.time() - t_start:.0f}s)", flush=True)
    preds = np.stack(preds)

    tag = (f"medsam_{args.input}" + (f"_m{args.margin}" if args.margin != 5 else "")
           + {"one": "", "per_component": "_multibox", "brain": "_brainbox"}[args.boxes]
           + (f"_j{args.jitter}" if args.jitter else "") + ("_test" if args.limit else ""))
    out = RESULTS / tag
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "preds.npy", np.packbits(preds, axis=-1))
    rows, summary = evaluate(preds, index)
    summary = save_eval(out, rows, summary, extra={
        "method": f"MedSAM ViT-B, input={args.input}, boxes={args.boxes}, margin={args.margin}px, jitter={args.jitter}px",
        "mean_boxes_per_slice": float(np.mean(n_boxes)),
        "n_params": int(sum(p.numel() for p in model.parameters())),
        "inference_ms_per_slice": 1000 * infer_s / max(len(index) - 1, 1), "device": str(device),
    })
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
