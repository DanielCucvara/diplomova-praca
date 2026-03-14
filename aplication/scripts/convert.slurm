#!/bin/bash
#SBATCH --job-name=nrrd2graph
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=16GB
#SBATCH --time=06:00:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err

# Load the SAME Python module that worked for installation
module load Python/3.9.6-GCCcore-11.2.0

# Activate your venv
source ~/implant_generation/venv/bin/activate

echo "=== STARTING JOB ==="
date
echo "Job ID: $SLURM_JOB_ID"
echo "Running on: $(hostname)"

# Force unbuffered output
export PYTHONUNBUFFERED=1

# Run conversion for Skullbreak
# echo "Processing Skullbreak dataset..."
# python ~/implant_generation/scripts/convert.py \
#   --input ~/implant_generation/dataset/skullbreak_training \
#   --output ~/implant_generation/processed/downsampled/skullbreak \
#   --dataset_type skullbreak

# echo "Skullbreak conversion completed with exit code: $?"

# Run conversion for training_set (Skullfix)
echo "Processing training_set dataset..."
python ~/implant_generation/scripts/convert_downsample.py \
 --input ~/implant_generation/dataset/training_set \
 --output ~/implant_generation/processed/downsampled/training_set \
 --dataset_type skullfix

echo "training_set conversion completed with exit code: $?"

echo "=== JOB COMPLETED ==="
date