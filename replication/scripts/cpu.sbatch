#!/bin/bash
#SBATCH --account=glab
#SBATCH --partition=short
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --output=/burg-archive/home/mck2199/ML-Project/replication/logs/cpu_%x_%A_%a.out
# Generic CPU job. Usage: sbatch [--array=A-B] --job-name=NAME scripts/cpu.sbatch script.py [args...]
source /burg-archive/home/mck2199/ML-Project/venv/bin/activate
export HDF5_USE_FILE_LOCKING=FALSE
python "$@"
