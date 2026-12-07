#!/bin/bash
# Optuna search, one worker per array task; all workers share one study (journal file in contrastive_learning/optuna/).
# 4 workers x 15 trials = 60 trials per study. Submit BOTH studies (real pairs, and the shuffled-pairs control):
#   sbatch --array=0-3 /scratch/dhanush/embeddings/contrastive_learning/run_optuna.sbatch C_optuna_real
#   sbatch --array=0-3 /scratch/dhanush/embeddings/contrastive_learning/run_optuna.sbatch C_optuna_shuffle --shuffle-pairs
# Report when both are done:
#   python optuna_cl.py --study C_optuna_real --report --control C_optuna_shuffle
#SBATCH --job-name=cl_optuna
#SBATCH --partition=gpuq
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=/scratch/dhanush/embeddings/contrastive_learning/logs/%x_%A_%a.out

set -euo pipefail
cd /scratch/dhanush/embeddings/contrastive_learning
export PATH=/gpfs/data/torcasso-lab/PERSONAL/dhanush/envs/nnunet_cl/bin:$PATH
unset PYTHONPATH PYTHONHOME
export nnUNet_raw=${nnUNet_raw:-$HOME/nnunet_tmp/raw}
export nnUNet_preprocessed=${nnUNet_preprocessed:-$HOME/nnunet_tmp/preprocessed}
export nnUNet_results=${nnUNet_results:-$HOME/nnunet_tmp/results}
mkdir -p "$nnUNet_raw" "$nnUNet_preprocessed" "$nnUNet_results"

STUDY=${1:?usage: sbatch --array=0-3 run_optuna.sbatch <study_name> [--shuffle-pairs]}; shift
[ -f /scratch/dhanush/embeddings/conch_v2_meanpool_pca16/emb_fold4.npz ] || { echo "plan-C targets missing: run run_v2_meanpool.sbatch once first"; exit 1; }
python -c "import optuna, torch, nnunetv2" || { echo "missing package: pip install optuna"; exit 1; }
sleep $(( ${SLURM_ARRAY_TASK_ID:-0} * 20 ))      # stagger workers so they don't create the study at the same moment
python -u optuna_cl.py --study "$STUDY" --n-trials 15 "$@"
