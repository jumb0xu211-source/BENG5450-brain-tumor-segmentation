#!/bin/bash
#SBATCH --job-name=nnunet_chain
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=1-00:00:00
#SBATCH --output=%x_%j.log
# Re-submit the same command after each 24 h job: finished steps are skipped.
# nnUNetTrainer_save10.py must be copied into nnunetv2/training/nnUNetTrainer/variants/ first.
set -e
source $SLURM_SUBMIT_DIR/env.sh
nvidia-smi --query-gpu=name --format=csv,noheader
R=$nnUNet_results/Dataset501_BraTSWholeTumor
predict() {
  OUT=$WORK/predictions/$1
  [ -f $OUT/timing.json ] && return 0
  mkdir -p $OUT; t0=$(date +%s)
  nnUNetv2_predict -i $nnUNet_raw/Dataset501_BraTSWholeTumor/imagesTs -o $OUT -d 501 -c 2d -f all -tr $1 -chk checkpoint_final.pth
  t1=$(date +%s); n=$(ls $OUT/*.nii.gz | wc -l); GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
  echo "{\"trainer\": \"$1\", \"n_volumes\": $n, \"total_seconds\": $((t1-t0)), \"gpu\": \"$GPU\"}" > $OUT/timing.json
}
for TR in nnUNetTrainer_100epochs nnUNetTrainer_save10; do
  if [ ! -f $R/${TR}__nnUNetPlans__2d/fold_all/checkpoint_final.pth ]; then
    echo "== $(date) training $TR"
    nnUNetv2_train 501 2d all -tr $TR --c
  fi
  echo "== $(date) predicting $TR"
  predict $TR
done
echo "ALL DONE $(date)"
