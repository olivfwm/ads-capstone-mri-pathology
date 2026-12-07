#!/bin/bash
#SBATCH --job-name=nnunet_train
#SBATCH --partition=gpuq
#SBATCH --account=torcasso-lab
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --array=0-4%2
#SBATCH --exclude=cri22cn423
#SBATCH --output=/home/mahimagoyal/nnunet/logs/%x_%A_%a.out

source ~/mri_env/bin/activate
hostname; ls -l /usr/bin/python3.11
export nnUNet_raw=/home/mahimagoyal/nnunet/nnUNet_raw
export nnUNet_preprocessed=/home/mahimagoyal/nnunet/nnUNet_preprocessed
export nnUNet_results=/scratch/mahimagoyal/nnunet_results
export nnUNet_n_proc_DA=6
export nnUNet_compile=0

nnUNetv2_train 1 3d_fullres ${SLURM_ARRAY_TASK_ID} -tr nnUNetTrainer_250epochs
