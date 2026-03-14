cd ~/implant_generation/scripts

# Create the optimal SLURM script
cat > train_skullbreak_gpu.slurm << 'EOF'
#!/bin/bash
#SBATCH --job-name=skullbreak_train
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100-sxm4:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32GB
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

module load Python/3.9.6-GCCcore-11.2.0
module load CUDA/11.4.1
source ~/implant_generation/venv/bin/activate
cd ~/implant_generation/scripts
python train_skullbreak.py
EOF

sbatch train_skullbreak_gpu.slurm