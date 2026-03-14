#!/bin/bash
#SBATCH --job-name=gnn_train_baseline_2
#SBATCH --partition=testing
#SBATCH --gres=gpu:a100-pcie:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16GB
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

echo "=== CONTINUING GNN TRAINING ==="
date
echo "Job ID: $SLURM_JOB_ID"

module load Python/3.9.6-GCCcore-11.2.0
module load CUDA/11.4.1

source ~/implant_generation/venv/bin/activate

nvidia-smi

cd ~/implant_generation/scripts
python train_baseline_2.py

echo "=== CONTINUED TRAINING COMPLETED ==="
date