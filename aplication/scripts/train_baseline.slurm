#!/bin/bash
#SBATCH --job-name=gnn_baseline
#SBATCH --partition=testing        # Use testing partition
#SBATCH --gres=gpu:a100-pcie:1    # Specific A100 PCIe request
#SBATCH --cpus-per-task=4
#SBATCH --mem=16GB
#SBATCH --time=01:00:00           # 1 hour max for testing partition
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

echo "=== GNN BASELINE TRAINING (testing partition) ==="
date
echo "Job ID: $SLURM_JOB_ID"
echo "Running on: $(hostname)"

# Load modules
module load Python/3.9.6-GCCcore-11.2.0
module load CUDA/11.4.1

# Activate venv
source ~/implant_generation/venv/bin/activate

# Show GPU info
nvidia-smi
python -c "import torch; print(f'PyTorch CUDA: {torch.cuda.is_available()}, GPU: {torch.cuda.get_device_name(0)}')"

# Run training
cd ~/implant_generation/scripts
python train_baseline.py

echo "=== TRAINING COMPLETED ==="
date