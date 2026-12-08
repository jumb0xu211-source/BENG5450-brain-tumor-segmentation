#!/bin/bash
set -e
module load miniconda
source "$(conda info --base)/etc/profile.d/conda.sh"
WORK=/nfs/roberts/project/beng4450/beng4450_jx349/beng5450
mkdir -p $WORK/nnUNet_raw $WORK/nnUNet_preprocessed $WORK/nnUNet_results
conda create -y -n nnunet python=3.11
conda activate nnunet
pip install --upgrade pip
pip install torch nnunetv2 nibabel
python -c "import torch, nnunetv2; print('torch', torch.__version__, '| nnunetv2 OK')"
echo "SETUP DONE"
