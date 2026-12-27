#!/bin/bash
#SBATCH --account=glab
#SBATCH --partition=short
#SBATCH --time=02:00:00
#SBATCH --gres=gpu:1
#SBATCH --constraint=a40
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --output=/burg-archive/home/mck2199/ML-Project/replication/logs/gpu1_%x_%j.out
#SBATCH --error=/burg-archive/home/mck2199/ML-Project/replication/logs/gpu1_%x_%j.err
# Generic 1-GPU job for diagnostics: runs `python "$@"` from IndiaWeatherBench/ in the project venv.
source /burg-archive/home/mck2199/ML-Project/venv/bin/activate
export HDF5_USE_FILE_LOCKING=FALSE
cd /burg-archive/home/mck2199/ML-Project/IndiaWeatherBench
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python "$@"
