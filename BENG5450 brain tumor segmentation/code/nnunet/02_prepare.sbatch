#!/bin/bash
#SBATCH --job-name=nnunet_prep
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=%x_%j.log
# Download MSD Task01, convert with our split, run nnU-Net planning + 2D preprocessing.
set -e
source $SLURM_SUBMIT_DIR/env.sh   # submit from the code/nnunet folder
cd $WORK
if [ ! -d Task01_BrainTumour/imagesTr ]; then
  wget -c -q https://msd-for-monai.s3-us-west-2.amazonaws.com/Task01_BrainTumour.tar
  tar -xf Task01_BrainTumour.tar --exclude='._*' && rm -f Task01_BrainTumour.tar
fi
python $CODE/nnunet/make_nnunet_dataset.py --msd $WORK/Task01_BrainTumour \
       --split $WORK/data/split.json --out $nnUNet_raw --workers 8
nnUNetv2_plan_and_preprocess -d 501 -c 2d -np 8 --verify_dataset_integrity
echo "prepare done"; date
