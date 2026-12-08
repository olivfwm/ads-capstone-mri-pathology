#!/bin/bash
#SBATCH --job-name=feat_uni
#SBATCH --partition=gpuq
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=/gpfs/data/torcasso-lab/PERSONAL/olivia/logs/%x_%j.out

# Usage:
#   sbatch run_extract.sbatch --cases CASE1 CASE2 ...    specific cases, one job
#   sbatch --array=0-49%4 run_extract.sbatch             one job per case (indices from --list-cases)
# Any arguments after the script name are passed to extract_features.py.

ME=/gpfs/data/torcasso-lab/PERSONAL/olivia
ARGS=("$@")
set --   # clear arguments so they are not passed to conda's activate script

unset PYTHONPATH
source $ME/miniforge3/bin/activate
conda activate $ME/envs/path
export HF_HOME=$ME/hf_cache
export HF_HUB_OFFLINE=1   # compute nodes may lack internet; weights come from the cache

nvidia-smi --query-gpu=name --format=csv,noheader
python $ME/code/extract_features.py --model uni "${ARGS[@]}"
