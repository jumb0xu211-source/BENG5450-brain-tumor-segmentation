#!/bin/bash
#SBATCH --job-name=nnunet_train
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=1-00:00:00
#SBATCH --output=%x_%j.log
# Usage:  sbatch -p $GPU_PART 03_train.sbatch nnUNetTrainer_100epochs   (short version, 100 epochs)
#         sbatch -p $GPU_PART 03_train.sbatch nnUNetTrainer             (full version, 1000 epochs)
# Re-submitting the same command continues from the last checkpoint (--c).
set -e
TRAINER=${1:-nnUNetTrainer}
source $SLURM_SUBMIT_DIR/env.sh   # submit from the code/nnunet folder
nvidia-smi --query-gpu=name,memory.total --format=csv
date; echo "trainer: $TRAINER"
nnUNetv2_train 501 2d all -tr $TRAINER --c
date
