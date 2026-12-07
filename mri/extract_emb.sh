#!/bin/bash
#SBATCH --job-name=nnunet_emb
#SBATCH --partition=gpuq
#SBATCH --account=torcasso-lab
#SBATCH --gres=gpu:nvidia_a100-pcie-40gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:40:00
#SBATCH --output=/home/mahimagoyal/nnunet/logs/%x_%j.out

source ~/mri_env/bin/activate
export nnUNet_raw=/home/mahimagoyal/nnunet/nnUNet_raw
export nnUNet_preprocessed=/home/mahimagoyal/nnunet/nnUNet_preprocessed
export nnUNet_results=/scratch/mahimagoyal/nnunet_results
export nnUNet_compile=0
hostname
python ~/nnunet/extract_embeddings.py --device cuda
