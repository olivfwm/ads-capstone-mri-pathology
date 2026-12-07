# Contrastive MRI–pathology alignment

Tests whether the MRI encoder (nnU-Net v2, fold-matched checkpoints) can be fine-tuned so that each patient's MRI representation lines up with the same patient's pathology representation, and whether that improves grade prediction (GG2 vs GG3+). Patient level, the same 5 folds as every other model.

**Owner:** Dhanush Ramachandran

## Files

| File | Purpose |
| --- | --- |
| `train_mri_contrastive.py` | Contrastive fine-tuning of the last decoder stage(s) of each fold's nnU-Net against frozen pathology targets. Symmetric InfoNCE (optional cosine term), keep-segmentation KL guard, inner-validation early stopping, fold check against nnU-Net's own validation patients, held-out retrieval and segmentation checks. Options: `--path-proj mlp\|identity`, `--proj-hidden`, `--fixed-tau`, `--loss infonce\|cosine\|both`, `--shuffle-pairs` (control). |
| `make_meanpool_targets.py` | Label-free pathology targets: per-patient mean of frozen tile features (from tile `.h5` files or from `pool_tile_features.py` output), PCA fitted on each fold's training patients only, saved in the same format as the ABMIL `emb_fold{k}.npz`. Prints a go/no-go check against the ABMIL targets. |
| `pool_tile_features.py` | Pools frozen UNI / CONCH tile features into one vector per patient (mean, std, 90th percentile). CPU only. |
| `optuna_cl.py` | Optuna (TPE) hyperparameter search over 10 settings. Objective uses inner-validation patients only; test retrieval is recorded for reporting but never used by the search. Run once on real pairs and once with `--shuffle-pairs` as a control; `--report --control` compares them. |
| `run_contrastive_eval.py` | Evaluates fine-tuned embeddings: MRI-only heads, paired comparison with the original embeddings, projection features, late fusion, embedding drift, retrieval, by-study results (Tables A–G). Needs `prediction_heads/mri/run_mri_patient_heads.py`. |
| `slurm/run_mri_contrastive.sbatch` | Original job script (first runs, ABMIL targets). Edit the block at the top before use. |
| `slurm/run_v2_meanpool.sbatch` | Plan C job: builds the label-free targets once, then trains. `new`, `original` or `custom` setup, one array task per seed. |
| `slurm/run_optuna.sbatch` | Optuna workers (array job sharing one study). |

## Cluster layout

The scripts expect to sit together in one folder next to the data, e.g.

```
<embeddings>/
  contrastive_learning/      all files from contrastive/ and contrastive/slurm/
  uni_v2/  conch_v2/         emb_fold{k}.npz, oof_predictions.csv (ABMIL v2, fold splits)
  frozen_pathology/          pooled_uni.npz, pooled_conch.npz
  mri_embeddings/            mri_emb_lesion_fold{k}.csv
  Dataset001_ProstatempMRI/imagesTr/
  patients.csv
```

The nnU-Net model folder and the `.mat` outlines are read from lab storage (paths set in the job scripts). Outputs, logs, the preprocessing cache and Optuna journals are written inside `contrastive_learning/` and are git-ignored. Environment: Python 3.10, torch (CUDA 12.6 build), nnunetv2, scikit-learn, h5py, optuna.

## How to run (plan C and the search)

```bash
cd <embeddings>/contrastive_learning
sbatch --array=0-2 run_v2_meanpool.sbatch new      C_new_twohead --path-proj mlp --proj-dim 8 --loss infonce --select-metric rank
sbatch --array=0-2 run_v2_meanpool.sbatch original C_original
sbatch --array=0-3 run_optuna.sbatch C_optuna_real
sbatch --array=0-3 --partition=sxmq run_optuna.sbatch C_optuna_shuffle --shuffle-pairs
python optuna_cl.py --study C_optuna_real --report --control C_optuna_shuffle
```

Always use a new `--out` / study name; the training script refuses to overwrite existing results.

## Results so far

| Round | Pathology target | Result |
| --- | --- | --- |
| First runs (3 variants) | UNI v2 ABMIL embeddings | MRI-only and fusion AUC not improved; held-out retrieval at chance; one variant significantly lowered fusion (paper Table 10). |
| Diagnosis | — | ABMIL targets separate the grade label perfectly on training patients (AUC 1.00), so the target carries little patient-specific signal. Across 252 combinations of MRI summary, pathology target and linear alignment, none retrieved above chance (best-of-search permutation p = .31). |
| Plan C (6 runs, 3 seeds each setup) | CONCH tile mean, PCA 16 (label-free, AUC 0.58 vs grade) | Retrieval at chance for both setups (mean rank 5.45 and 5.49 vs chance 5.21). The small-head setup reduced memorization (training loss about 3 vs 0.3), segmentation preserved (agreement ≥ 0.96). |
| Optuna search | CONCH tile mean, PCA 16 | Pending. |

Conclusion so far: with one MRI–pathology pair per patient and about 30 training pairs per fold, MRI and pathology share too little patient-level signal to align. Lesion-level pairing (MRI lesion ↔ its own tissue region) is the suggested next step.
