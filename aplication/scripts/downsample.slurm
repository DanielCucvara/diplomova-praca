#!/bin/bash
#SBATCH --job-name=downsample_skullbreak
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:40:00
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --output=downsample_%j.out
#SBATCH --error=downsample_%j.err

# Load the SAME Python module that worked for installation
module load Python/3.9.6-GCCcore-11.2.0

# Load Python environment
source ~/implant_generation/venv/bin/activate

# Run the downsampling script
python ~/implant_generation/scripts/downsample.py