#!/bin/bash
#SBATCH --account=glab
#SBATCH --job-name=iwb_heat
#SBATCH --output=/burg-archive/home/mck2199/ML-Project/replication/logs/eval_heat_%j.out
#SBATCH --error=/burg-archive/home/mck2199/ML-Project/replication/logs/eval_heat_%j.err
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --gres=gpu:1
#SBATCH --constraint="a100|a40"
#SBATCH --partition=short

# 120 h TMP rollouts over test 2019 for the heat analysis (replication/scripts/eval_heat.py).
# Usage: sbatch --export=MODEL=baseline|gt|crps_v2|gt_crps,CKPT=/path/to.ckpt[,MEMBERS=16,STRIDE=1,OFFSET=0,TBS=8,CHUNK=4] scripts/eval_heat.sbatch
# Defaults per model: deterministic TBS=8; crps_v2 TBS=2 MEMBERS=16; gt_crps TBS=1 MEMBERS=16 STRIDE=2 (00/12 UTC inits), members in chunks of CHUNK.
set -u
MODEL=${MODEL:?}; CKPT=${CKPT:?}
PROJ=/burg-archive/home/mck2199/ML-Project
DATA=$PROJ/data/indibench_h5_full
case "$MODEL" in
  baseline) CONFIG=$PROJ/configs/boundary_forcing_unet.yaml ;;
  gt)       CONFIG=$PROJ/configs/boundary_forcing_gt.yaml ;;
  era5land) CONFIG=$PROJ/configs/boundary_forcing_unet_era5land.yaml ;;
  gt_era5land) CONFIG=$PROJ/configs/boundary_forcing_gt_era5land.yaml ;;
  crps_v2)  CONFIG=$PROJ/configs/boundary_forcing_unet_crps_v2.yaml; export IWB_MODULE=crps ;;
  gt_crps)  CONFIG=$PROJ/configs/boundary_forcing_gt_crps.yaml; export IWB_MODULE=crps ;;
  *) echo "bad MODEL=$MODEL"; exit 1 ;;
esac
EXTRA=""
# weights are loaded by eval_heat.py; the CRPS configs' init_from_ckpt is switched off so nothing else is loaded
case "$MODEL" in
  crps_v2) : ${TBS:=2}; : ${MEMBERS:=16}; EXTRA="--model.init_from_ckpt=" ;;
  gt_crps) : ${TBS:=1}; : ${MEMBERS:=16}; : ${STRIDE:=2}; EXTRA="--model.init_from_ckpt= --model.eval_member_chunk=${CHUNK:-4}" ;;
esac
case "$MODEL" in gt|gt_crps|gt_era5land) EXTRA="$EXTRA --model.net.init_args.graph_dir_path=/burg/glab/users/mck2199/IndiaWeatherBench/graphs/multiscale" ;; esac

source $PROJ/venv/bin/activate
export HDF5_USE_FILE_LOCKING=FALSE
cd $PROJ/IndiaWeatherBench
echo "MODEL=$MODEL CKPT=$CKPT MEMBERS=${MEMBERS:-1} STRIDE=${STRIDE:-1} OFFSET=${OFFSET:-0} TBS=${TBS:-8} START=$(date)"

python $PROJ/replication/scripts/eval_heat.py \
    --model $MODEL --ckpt $CKPT --members ${MEMBERS:-0} --stride ${STRIDE:-1} --offset ${OFFSET:-0} \
    --batch-size ${TBS:-8} --num-workers 6 \
    -- \
    --config $CONFIG \
    --trainer.devices=1 \
    --data.root_dir=$DATA \
    --data.n_test_outoput_steps=20 \
    --data.num_workers=6 \
    $EXTRA ${OVERRIDES:-}

echo "END=$(date)"
