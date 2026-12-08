#!/bin/bash
# Train the three U-Net variants one after another (about 4 h each on an M5 Mac).
# Safe to re-run: each run continues from its last finished epoch (--resume).
cd "$(dirname "$0")/.."
for spec in "baseline --loss dicebce" "abl_dice --loss dice" "abl_noaug --loss dicebce --no-aug"; do
  set -- $spec
  run=$1; shift
  mkdir -p results/unet_$run
  echo "===== $(date) start $run ====="
  python3.12 code/train_unet.py --run $run "$@" --resume 2>&1 | tee -a results/unet_$run/stdout.txt
  python3.12 code/eval_unet.py --run $run 2>&1 | tee -a results/unet_$run/stdout.txt
done
echo "===== $(date) all U-Net runs finished ====="
