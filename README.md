# Brain Tumor Segmentation on BraTS: U-Net vs. nnU-Net vs. MedSAM

BENG 5450 coding project (Junbo Xu, Yale University, December 2026).

Whole-tumor segmentation on 2D axial MRI slices of the Medical Segmentation Decathlon
Task01 (BraTS, 484 patients). Three methods are compared on the same 97 test patients
(6,044 slices) with the same evaluation code:

- **U-Net** written from scratch in PyTorch (7.76 M parameters)
- **nnU-Net v2**, 2D and 3D full-resolution configurations
- **MedSAM** (ViT-B), no training, bounding-box prompts

## Files

| File | Purpose |
|---|---|
| `code/prepare_data.py` | Patient-level split (339 / 48 / 97), z-score normalisation, axial slices, test index |
| `code/unet.py` | 2D U-Net written from scratch |
| `code/train_unet.py` | Training loop, Dice + BCE loss, GPU data augmentation, validation, checkpoints |
| `code/run_unet_all.sh` | Trains and evaluates the baseline and the two ablation runs |
| `code/common.py` | Shared evaluation (Dice, HD95, per-slice and per-patient results) used by every method |
| `code/eval_unet.py` | Evaluates a trained U-Net on the test slices |
| `code/eval_nnunet.py` | Scores nnU-Net predictions on the same test slices |
| `code/medsam_eval.py` | MedSAM inference with box prompts (one box, one box per part, noisy boxes, whole-brain box) |
| `code/stats.py` | Paired statistics between methods: per-patient Dice, bootstrap 95% CI, Wilcoxon signed-rank test |
| `code/compare_volume.py` | Volume-level checks: 3D Dice, false positives on tumor-free slices, small tumors |
| `code/check_pipeline.py` | Sanity checks of data, labels and augmentation |
| `code/nnunet/` | Dataset conversion and SLURM scripts for nnU-Net on the Yale Bouchet cluster; custom trainers that save a checkpoint every 10 epochs |

## How to run

1. Download `Task01_BrainTumour.tar` from the Medical Segmentation Decathlon (http://medicaldecathlon.com) and extract it to `data/Task01_BrainTumour`.
2. `python code/prepare_data.py`, then `python code/prepare_data.py --finalize`
3. U-Net: `bash code/run_unet_all.sh`
4. nnU-Net: see the scripts in `code/nnunet/` (SLURM).
5. MedSAM: `pip install segment-anything`, put the official checkpoint at `models/medsam_vit_b.pth`, then `python code/medsam_eval.py --input flair --boxes per_component`
6. Volume-level comparison: `python code/compare_volume.py`
7. Statistics reported in the paper: `python code/stats.py`

Data, trained models and results are not included because of their size.
