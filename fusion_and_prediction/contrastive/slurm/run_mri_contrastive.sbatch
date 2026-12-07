#!/bin/bash
# Submit from inside contrastive_learning/:
#   sbatch run_mri_contrastive.sbatch uni --smoke --folds 0   (quick pipeline check first, ~10-20 min)
#   sbatch run_mri_contrastive.sbatch uni                     (aligns MRI to UNI embeddings, 5 folds)
#   sbatch run_mri_contrastive.sbatch conch                   (aligns MRI to CONCH embeddings, 5 folds)
# Extra flags after the encoder name go straight to the script (a later --folds overrides the default 0-4).
#SBATCH --job-name=mri_contrastive
#SBATCH --partition=gpuq                 # EDIT: your A100 partition name
#SBATCH --gres=gpu:a100:1                # EDIT if your cluster names the GPU differently (e.g. gpu:1 + --constraint=a100)
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
mkdir -p logs

# ============================ EDIT THESE FOUR LINES ============================
# Python >= 3.9 environment with torch (CUDA) + nnunetv2 + nibabel + scipy + pandas + h5py:
# either a venv folder (contains bin/activate) or a conda environment name.
PYTHON_ENV=$HOME/envs/nnunet_cl
# Folder holding <case>_0000.nii.gz / <case>_0001.nii.gz (default: next to contrastive_learning/)
RAW_DIR=$(dirname "$PWD")/Dataset001_ProstatempMRI/imagesTr
# Parent folder holding plans.json, dataset.json and fold_0 ... fold_4 (each with checkpoint_final.pth)
MODEL_DIR=/path/to/nnUNetTrainer_250epochs__nnUNetPlans__3d_fullres
# Folder with the *_cons_pts.mat files (per-lesion outlines)
MAT_DIR=/gpfs/data/torcasso-lab/DATA/HM-MRI_and_PATH_MSADS2026/HM-MRI_data
# ===============================================================================

if [ -f "${PYTHON_ENV}/bin/activate" ]; then
    source "${PYTHON_ENV}/bin/activate"
else
    source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate "${PYTHON_ENV}"
fi

# nnU-Net v2 warns if these are unset; the script passes all paths explicitly, so any writable folder works
export nnUNet_raw=${nnUNet_raw:-$HOME/nnunet_tmp/raw}
export nnUNet_preprocessed=${nnUNet_preprocessed:-$HOME/nnunet_tmp/preprocessed}
export nnUNet_results=${nnUNet_results:-$HOME/nnunet_tmp/results}
mkdir -p "$nnUNet_raw" "$nnUNet_preprocessed" "$nnUNet_results"

for d in "$RAW_DIR" "$MODEL_DIR" "$MAT_DIR"; do
    [ -d "$d" ] || { echo "Folder not found: $d  (edit the lines at the top of this file)"; exit 1; }
done

ENC=${1:-uni}; shift || true
nvidia-smi
python -c "import torch, nnunetv2; print('torch', torch.__version__, '| CUDA available:', torch.cuda.is_available())"
python -u train_mri_contrastive.py --path-enc "${ENC}" --raw-dir "${RAW_DIR}" --model-dir "${MODEL_DIR}" \
    --mat-dir "${MAT_DIR}" --folds 0 1 2 3 4 "$@"
