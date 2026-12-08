#!/bin/bash
#SBATCH --job-name=nnunet_3d
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=1-00:00:00
#SBATCH --output=%x_%j.log
# 3d_fullres nnU-Net: preprocess (once) -> train 250 epochs (resumable) -> predict test set.
# Re-submit the same command if the 24 h limit stops it: finished steps are skipped.
set -e
source $SLURM_SUBMIT_DIR/env.sh
nvidia-smi --query-gpu=name --format=csv,noheader
TR=nnUNetTrainer_250epochs_save10
P=$nnUNet_preprocessed/Dataset501_BraTSWholeTumor
R=$nnUNet_results/Dataset501_BraTSWholeTumor/${TR}__nnUNetPlans__3d_fullres/fold_all
if [ ! -d $P/nnUNetPlans_3d_fullres ] || [ $(ls $P/nnUNetPlans_3d_fullres | wc -l) -lt 387 ]; then
  echo "== $(date) preprocessing 3d_fullres"
  nnUNetv2_preprocess -d 501 -c 3d_fullres -np 8
fi
if [ ! -f $R/checkpoint_final.pth ]; then
  echo "== $(date) training $TR 3d_fullres"
  nnUNetv2_train 501 3d_fullres all -tr $TR --c
fi
OUT=$WORK/predictions/${TR}_3d
if [ ! -f $OUT/timing.json ]; then
  echo "== $(date) predicting"
  mkdir -p $OUT; t0=$(date +%s)
  nnUNetv2_predict -i $nnUNet_raw/Dataset501_BraTSWholeTumor/imagesTs -o $OUT -d 501 -c 3d_fullres -f all -tr $TR -chk checkpoint_final.pth
  t1=$(date +%s); n=$(ls $OUT/*.nii.gz | wc -l); GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
  echo "{\"trainer\": \"$TR 3d_fullres\", \"n_volumes\": $n, \"total_seconds\": $((t1-t0)), \"gpu\": \"$GPU\"}" > $OUT/timing.json
fi
echo "ALL DONE $(date)"
