#!/bin/bash
#SBATCH --job-name=nnunet_pred
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=%x_%j.log
# Usage:  sbatch -p $GPU_PART 04_predict.sbatch nnUNetTrainer_100epochs
set -e
TRAINER=${1:-nnUNetTrainer}
source $SLURM_SUBMIT_DIR/env.sh   # submit from the code/nnunet folder
OUT=$WORK/predictions/$TRAINER
mkdir -p $OUT
t0=$(date +%s)
nnUNetv2_predict -i $nnUNet_raw/Dataset501_BraTSWholeTumor/imagesTs -o $OUT \
                 -d 501 -c 2d -f all -tr $TRAINER -chk checkpoint_final.pth
t1=$(date +%s)
n=$(ls $OUT/*.nii.gz | wc -l)
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
echo "{\"trainer\": \"$TRAINER\", \"n_volumes\": $n, \"total_seconds\": $((t1-t0)), \"gpu\": \"$GPU\"}" > $OUT/timing.json
cat $OUT/timing.json
