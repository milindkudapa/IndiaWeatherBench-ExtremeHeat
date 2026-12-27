#!/bin/bash
#SBATCH --account=glab
#SBATCH --job-name=iwb_test
#SBATCH --output=/burg-archive/home/mck2199/ML-Project/replication/logs/test_rep_%j.out
#SBATCH --error=/burg-archive/home/mck2199/ML-Project/replication/logs/test_rep_%j.err
#SBATCH --time=03:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --gres=gpu:1
#SBATCH --constraint="a100|a40"
#SBATCH --partition=short

# Evaluate a checkpoint on test 2019 with 20-step (120h) rollouts, like the paper's Fig. 1.
# Usage: sbatch --export=MODEL=baseline|era5land|gc|crps|gt|gt_crps|crps_v2,CKPT=/path/to.ckpt[,MEMBERS=n,TBS=n]  (TBS default 8; crps 2; gt_crps 1 with MEMBERS 8) scripts/test_replication.sbatch
set -u
MODEL=${MODEL:?}; CKPT=${CKPT:?}
PROJ=/burg-archive/home/mck2199/ML-Project
RUN_ROOT=/burg/glab/users/mck2199/IndiaWeatherBench/runs
case "$MODEL" in
  baseline) CONFIG=$PROJ/configs/boundary_forcing_unet.yaml;          DATA=$PROJ/data/indibench_h5_full ;;
  era5land) CONFIG=$PROJ/configs/boundary_forcing_unet_era5land.yaml; DATA=$PROJ/data/indibench_h5_full ;;
  gt_era5land) CONFIG=$PROJ/configs/boundary_forcing_gt_era5land.yaml; DATA=$PROJ/data/indibench_h5_full ;;
  gc)       CONFIG=$PROJ/IndiaWeatherBench/configs/boundary_forcing_gc.yaml; DATA=$PROJ/data/indibench_h5_full ;;
  crps)     CONFIG=$PROJ/configs/boundary_forcing_unet_crps.yaml; DATA=$PROJ/data/indibench_h5_full; export IWB_MODULE=crps ;;
  crps_v2)  CONFIG=$PROJ/configs/boundary_forcing_unet_crps_v2.yaml; DATA=$PROJ/data/indibench_h5_full; export IWB_MODULE=crps ;;
  gt)       CONFIG=$PROJ/configs/boundary_forcing_gt.yaml;      DATA=$PROJ/data/indibench_h5_full ;;
  gt_crps)  CONFIG=$PROJ/configs/boundary_forcing_gt_crps.yaml; DATA=$PROJ/data/indibench_h5_full; export IWB_MODULE=crps ;;
  *) echo "bad MODEL=$MODEL"; exit 1 ;;
esac
# DATASET=<dir under $PROJ/data> overrides the per-model data root (e.g. DATASET=indibench_h5_full after the
# 2026-10-15 train-split repair). IWB_ALLOW_TIME_GAPS=1 lets the old gapped trees load.
[ -n "${DATASET:-}" ] && DATA=$PROJ/data/$DATASET
echo "DATA=$DATA IWB_ALLOW_TIME_GAPS=${IWB_ALLOW_TIME_GAPS:-unset}"
EXTRA=""
# weights come from --ckpt_path; 2 inputs x 16 members = 32 forecasts per pass (val used 4 x 8 on 25 GB)
case "$MODEL" in
  crps|crps_v2) : ${TBS:=2}; EXTRA="--model.init_from_ckpt= --model.n_members_eval=${MEMBERS:-16}" ;;
  # graph ensemble: members go through the 65k-node net 4 at a time (eval_member_chunk), 8 members at once OOM
  gt_crps)      : ${TBS:=1}; EXTRA="--model.init_from_ckpt= --model.n_members_eval=${MEMBERS:-8} --model.eval_member_chunk=4" ;;
esac
case "$MODEL" in gc|gt|gt_crps|gt_era5land) EXTRA="$EXTRA --model.net.init_args.graph_dir_path=/burg/glab/users/mck2199/IndiaWeatherBench/graphs/multiscale" ;; esac
TAG=$(basename "$(dirname "$(dirname "$CKPT")")")_$(basename "$CKPT" .ckpt)

source $PROJ/venv/bin/activate
export HDF5_USE_FILE_LOCKING=FALSE
cd $PROJ/IndiaWeatherBench
echo "MODEL=$MODEL CKPT=$CKPT TAG=$TAG START=$(date)"

python test_boundary_forcing.py \
    --config $CONFIG \
    --ckpt_path $CKPT \
    --trainer.default_root_dir=$RUN_ROOT \
    --trainer.logger.init_args.name=test_${MODEL}_${TAG} \
    --trainer.logger.init_args.project=india_benchmark_replication \
    --trainer.devices=1 \
    --data.root_dir=$DATA \
    --data.n_test_outoput_steps=20 \
    --data.batch_size=${TBS:-8} \
    --data.num_workers=6 \
    $EXTRA ${OVERRIDES:-}

echo "END=$(date)"
