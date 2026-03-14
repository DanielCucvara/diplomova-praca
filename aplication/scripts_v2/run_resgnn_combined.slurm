#!/bin/bash
#SBATCH --job-name=resgnn_combined
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100-sxm4:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32GB
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

echo "=== TRAINING SimpleResGNN ON COMBINED DATASET ==="
date
echo "Job ID: $SLURM_JOB_ID"

module load Python/3.9.6-GCCcore-11.2.0
module load CUDA/11.4.1

source ~/implant_generation/venv/bin/activate

mkdir -p logs

echo "=== GPU INFO ==="
nvidia-smi
python -c "import torch; print(f'PyTorch sees: {torch.cuda.device_count()} GPUs')"

cd ~/implant_generation/scripts

echo "=== STARTING TRAINING SCRIPT ==="
python train_resgnn_combined.py

echo "=== TRAINING COMPLETED ==="
date
