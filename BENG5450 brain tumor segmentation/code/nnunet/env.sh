# Shared settings for all Bouchet scripts.
export WORK=${WORK:-/nfs/roberts/project/beng4450/beng4450_jx349/beng5450}
export CODE=$WORK/code
export nnUNet_raw=$WORK/nnUNet_raw
export nnUNet_preprocessed=$WORK/nnUNet_preprocessed
export nnUNet_results=$WORK/nnUNet_results
export nnUNet_n_proc_DA=8
export CPU_PART=${CPU_PART:-education}
export GPU_PART=${GPU_PART:-education_gpu}
module load miniconda 2>/dev/null
source "$(conda info --base)/etc/profile.d/conda.sh" 2>/dev/null
conda activate nnunet 2>/dev/null
