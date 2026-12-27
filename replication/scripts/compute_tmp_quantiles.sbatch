#!/bin/bash
#SBATCH --account=glab
#SBATCH --partition=short
#SBATCH --job-name=tmp_quantiles
#SBATCH --output=/burg-archive/home/mck2199/ML-Project/replication/logs/tmp_quantiles_%j.out
#SBATCH --error=/burg-archive/home/mck2199/ML-Project/replication/logs/tmp_quantiles_%j.err
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
# Per-pixel TMP quantiles over the train split. Usage: sbatch scripts/compute_tmp_quantiles.sbatch
PROJ=/burg-archive/home/mck2199/ML-Project
source $PROJ/venv/bin/activate
export HDF5_USE_FILE_LOCKING=FALSE
python $PROJ/replication/scripts/compute_tmp_quantiles.py
