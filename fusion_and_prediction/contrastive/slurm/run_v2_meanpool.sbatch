#!/bin/bash
# Plan C: contrastive fine-tuning against label-free pathology targets (per-patient average of frozen CONCH tile
# features, PCA fitted on each fold's training patients). v2 fold splits. One array task per seed.
#
# Layout: /scratch/dhanush/embeddings/{contrastive_learning (this file), conch_v2, frozen_pathology/pooled_conch.npz,
#          Dataset001_ProstatempMRI, mri_embeddings, patients.csv}
# Files live on scratch, the environment on gpfs; submit from ANY folder (the job moves into the code folder itself):
#   sbatch --array=0-2 /scratch/dhanush/embeddings/contrastive_learning/run_v2_meanpool.sbatch new      C_new
#   sbatch --array=0-2 /scratch/dhanush/embeddings/contrastive_learning/run_v2_meanpool.sbatch original C_original
# Outputs: /scratch/dhanush/embeddings/contrastive_learning/outputs/<name>_seed<seed>/
# Logs:    /scratch/dhanush/embeddings/contrastive_learning/logs/cl_v2_meanpool_<jobid>_<task>.out
#SBATCH --job-name=cl_v2_meanpool
#SBATCH --partition=gpuq
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=/scratch/dhanush/embeddings/contrastive_learning/logs/%x_%A_%a.out

set -euo pipefail
CODE=/scratch/dhanush/embeddings/contrastive_learning      # code + outputs (scratch)
cd "$CODE"

# ============================ SETTINGS ============================
export PATH=/gpfs/data/torcasso-lab/PERSONAL/dhanush/envs/nnunet_cl/bin:$PATH
unset PYTHONPATH PYTHONHOME
EMB=/scratch/dhanush/embeddings                         # data folder (scratch)
POOLED=$EMB/frozen_pathology/pooled_conch.npz           # from pool_tile_features.py
REF_DIR=$EMB/conch_v2                                   # v2 patients + fold splits
TARGET_DIR=$EMB/conch_v2_meanpool_pca16
PCA=16
RAW_DIR=$EMB/Dataset001_ProstatempMRI/imagesTr
MODEL_DIR=/gpfs/data/torcasso-lab/PERSONAL/mahima/nnunet_models/nnUNetTrainer_250epochs__nnUNetPlans__3d_fullres
MAT_DIR=/gpfs/data/torcasso-lab/DATA/HM-MRI_and_PATH_MSADS2026/HM-MRI_data
SEEDS=(2026 2027 2028)
# ==================================================================

SETUP=${1:?usage: sbatch --array=0-2 run_v2_meanpool.sbatch <new|original|custom> <out_name> [extra flags]}
NAME=${2:?usage: sbatch --array=0-2 run_v2_meanpool.sbatch <new|original> <out_name> [extra flags]}
shift 2
SEED=${SEEDS[${SLURM_ARRAY_TASK_ID:-0}]}

case "$SETUP" in
  new)       # fixed 16-d pathology space, linear MRI head, cosine loss, fixed temperature, last decoder stage only
    FLAGS="--path-proj identity --proj-hidden 0 --loss cosine --fixed-tau --tau 0.1 --wd 1e-2 --select-metric cos --unfreeze last1" ;;
  original)  # the first run's settings (two 128-d MLP heads, learnable temperature, InfoNCE, last two stages)
    FLAGS="--path-proj mlp --proj-hidden 256 --proj-dim 128 --loss infonce --tau 0.07 --wd 1e-4 --select-metric rank --unfreeze last2" ;;
  custom)    # everything from the extra flags (e.g. the Optuna best trial)
    FLAGS="--path-proj mlp --select-metric rank" ;;
  *) echo "setup must be 'new', 'original' or 'custom'"; exit 1 ;;
esac

export nnUNet_raw=${nnUNet_raw:-$HOME/nnunet_tmp/raw}
export nnUNet_preprocessed=${nnUNet_preprocessed:-$HOME/nnunet_tmp/preprocessed}
export nnUNet_results=${nnUNet_results:-$HOME/nnunet_tmp/results}
mkdir -p "$nnUNet_raw" "$nnUNet_preprocessed" "$nnUNet_results"

for d in "$REF_DIR" "$RAW_DIR" "$MODEL_DIR" "$MAT_DIR"; do
    [ -d "$d" ] || { echo "Folder not found: $d"; exit 1; }
done
[ -f "$POOLED" ] || { echo "Pooled tile features not found: $POOLED"; exit 1; }
python -c "import torch, nnunetv2, sklearn" || { echo "Environment problem: check the PATH line above"; exit 1; }

# 1. Targets (seconds). Built once; a lock stops parallel array tasks from building them at the same time.
(
  flock 9
  if [ -f "$TARGET_DIR/emb_fold4.npz" ]; then
      echo "Using existing targets in $TARGET_DIR"
  else
      python -u make_meanpool_targets.py --pooled "$POOLED" --ref-dir "$REF_DIR" \
          --mri-emb-dir "$EMB/mri_embeddings" --out "$TARGET_DIR" --pca "$PCA"
  fi
) 9>"$TARGET_DIR.lock"

# 2. Contrastive training, all 5 folds, this task's seed
echo "setup=$SETUP name=$NAME seed=$SEED flags: $FLAGS $*"
nvidia-smi
python -u train_mri_contrastive.py --path-enc conch --path-dir "$TARGET_DIR" \
    --raw-dir "$RAW_DIR" --model-dir "$MODEL_DIR" --mat-dir "$MAT_DIR" --folds 0 1 2 3 4 \
    --seed "$SEED" $FLAGS --out "outputs/${NAME}_seed${SEED}" "$@"
