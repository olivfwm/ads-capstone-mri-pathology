# MRI branch: prostate MRI embeddings for MRI–pathology fusion

Code for the MRI branch of a multimodal project that combines prostate MRI and pathology to predict
whether a patient's worst tumor is high grade (grade group 3 or higher, 4+3 or worse) or not.

**No patient data, images, embeddings or trained models are included in this repository.**

## What it does
1. Builds an nnU-Net dataset from T2 and ADC scans with radiologist cancer outlines
   (cancer, outlined benign as background, unoutlined tissue as an "ignore" label).
2. Trains a 3D full-resolution nnU-Net (250 epochs, 5 folds) on patient-level folds shared with the
   pathology and fusion teams, so no patient is in both training and testing.
3. Extracts a 32-number MRI embedding per lesion (mean of the last decoder layer inside each cancer
   outline) and per patient (mean, or max, over the patient's lesions).
4. Fits a simple MRI-only classifier (standardize + L2 logistic regression, fixed settings, no tuning)
   and writes out-of-fold predictions for late fusion.

## Order of scripts
| Step | File | Purpose |
|---|---|---|
| 1 | `make_splits.py` | Writes the shared patient folds into nnU-Net's split file |
| 2 | `train_folds.sh` | Trains the 5 folds (Slurm job array, A100 GPUs) |
| 3 | `extract_embeddings.py` / `extract_emb.sh` | Lesion and patient MRI embeddings per fold |
| 4 | `mri_predictions.py` | Out-of-fold MRI-only predictions per fold |
| 5 | `mri_baseline.py` | MRI-only baseline AUC with bootstrap interval |

## Environment
Python 3.11, PyTorch built for CUDA 12.6, nnU-Net v2. See `requirements.txt`.
Set `nnUNet_compile=0` if `torch.compile` fails on your cluster.

## Things to edit before running
Paths in the scripts point to the original cluster (data, model and results folders, and the fold table).
Change them to your own locations.

## Key choices
- Each scan is measured on its own grid, with its own outline mask. No resampling between T2 and ADC masks.
- Unoutlined tissue is "ignore", not benign, because small low-grade tumors are often not outlined.
- Settings of the downstream classifier are fixed in advance, so test results are not tuned.

## Limitations
About 48 patients, so confidence intervals are wide. The nnU-Net is trained to find cancer, not to grade it.
Lesion-level grades were not linked to the MRI lesions, so the analysis is at patient level.

## Credits
nnU-Net: Isensee et al., Nature Methods 2021.
