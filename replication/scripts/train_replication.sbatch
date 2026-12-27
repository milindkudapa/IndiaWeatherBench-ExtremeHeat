#!/bin/bash
#SBATCH --account=glab
#SBATCH --job-name=iwb_train
#SBATCH --output=/burg-archive/home/mck2199/ML-Project/replication/logs/train_rep_%x_%j.out
#SBATCH --error=/burg-archive/home/mck2199/ML-Project/replication/logs/train_rep_%x_%j.err
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=2
#SBATCH --cpus-per-task=8
#SBATCH --mem=110G
#SBATCH --gres=gpu:2
#SBATCH --constraint="a100|a40"
#SBATCH --partition=short
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=mck2199@columbia.edu

# Paper-faithful replication (arXiv 2509.00653 Sec. 5): 100 epochs, effective batch 32,
# lr 2e-4, 10-epoch warmup + cosine. 2x A100 DDP, 16 samples/GPU.
# Usage:  sbatch --export=MODEL=baseline|era5land|gc|crps|gt|gt_crps|crps_v2[,TEST=1][,BS=n][,ACCUM=k][,LR=x][,TAG=t] scripts/train_replication.sbatch
#         or replication/scripts/submit_chain.sh MODEL N [sbatch args]  (exports the whole env, so OVERRIDES with spaces works).
#         4 GPUs on 2 nodes: add --nodes=2 --constraint="[a100|a40]". The brackets force one GPU type on both nodes
#         (plain "a100|a40" may mix A100 and A40). NGPU=2*nodes, effective batch = NGPU*BS*ACCUM; gc/gt/gt_crps/crps_v2
#         default ACCUM to 32/NGPU/BS so the effective batch stays 32 on 1 or 2 nodes (and refuse to start if it is not 32).
# TAG=<t> appends _<t> to RUN_NAME. OVERRIDES="<cli args>" is appended verbatim to the command (e.g. "--trainer.max_epochs=50").
# TEST=1 runs 150 train / 10 val batches with NCCL_DEBUG=INFO; grep 'NET/IB' in the .out to confirm NCCL uses InfiniBand.
# gt = GraphTransformer-LAM (configs/boundary_forcing_gt.yaml, same multiscale graph as gc).
# gt_crps / crps_v2 = CRPS fine-tunes of gt / crps with multi-scale and threshold-weighted CRPS terms
#      (configs/boundary_forcing_gt_crps.yaml, configs/boundary_forcing_unet_crps_v2.yaml; crps_v2 trains 2-step rollouts).
# crps = CRPS-trained ensemble UNet fine-tuned from the baseline (configs/boundary_forcing_unet_crps.yaml,
#        IWB_MODULE=crps selects india_benchmark/models/boundary_forcing_crps_module.py).
# gc = GraphCast-style GraphLAM (upstream configs/boundary_forcing_gc.yaml, graph built with
# india_benchmark/models/neural_lam/create_graph.py from norm_params.json lat/lon).
# Re-running the same MODEL resumes from <RUN_ROOT>/<RUN_NAME>/checkpoints/last.ckpt.
set -u
MODEL=${MODEL:?set MODEL=baseline, era5land, gc, crps, gt, gt_crps or crps_v2}
TEST=${TEST:-0}
WORKERS=${WORKERS:-4}   # 8 per rank overflowed /dev/shm (bus error) on g282

PROJ=/burg-archive/home/mck2199/ML-Project
RUN_ROOT=/burg/glab/users/mck2199/IndiaWeatherBench/runs
GRAPH=/burg/glab/users/mck2199/IndiaWeatherBench/graphs/multiscale
NGPU=$((2*SLURM_NNODES))
case "$MODEL" in
  baseline) CONFIG=$PROJ/configs/boundary_forcing_unet.yaml;          DATA=$PROJ/data/indibench_h5_full ;;
  era5land) CONFIG=$PROJ/configs/boundary_forcing_unet_era5land.yaml; DATA=$PROJ/data/indibench_h5_full ;;
  gt_era5land) CONFIG=$PROJ/configs/boundary_forcing_gt_era5land.yaml; DATA=$PROJ/data/indibench_h5_full
            : ${BS:=1}; : ${ACCUM:=$((32/NGPU/BS))} ;;
  gc)       CONFIG=$PROJ/IndiaWeatherBench/configs/boundary_forcing_gc.yaml; DATA=$PROJ/data/indibench_h5_full
            : ${BS:=1}; : ${ACCUM:=$((32/NGPU/BS))} ;;   # GraphLAM OOMs at batch >=4; BS=2 fits A40 (33 GB) but not reliably A100
  crps)     CONFIG=$PROJ/configs/boundary_forcing_unet_crps.yaml;     DATA=$PROJ/data/indibench_h5_full
            export IWB_MODULE=crps; : ${LR:=5e-5}; : ${BS:=4}; : ${ACCUM:=4} ;;   # 4 members x 4 inputs = 16 samples/GPU
  gt)       CONFIG=$PROJ/configs/boundary_forcing_gt.yaml;            DATA=$PROJ/data/indibench_h5_full
            : ${BS:=1}; : ${ACCUM:=$((32/NGPU/BS))} ;;   # 1 sample/GPU (graph nets OOM at >=4), accumulate to 32
  gt_crps)  CONFIG=$PROJ/configs/boundary_forcing_gt_crps.yaml;       DATA=$PROJ/data/indibench_h5_full
            export IWB_MODULE=crps; : ${LR:=5e-5}; : ${BS:=1}; : ${ACCUM:=$((32/NGPU/BS))} ;;
  crps_v2)  CONFIG=$PROJ/configs/boundary_forcing_unet_crps_v2.yaml;  DATA=$PROJ/data/indibench_h5_full
            export IWB_MODULE=crps; : ${LR:=5e-5}; : ${BS:=4}; : ${ACCUM:=$((32/NGPU/BS))} ;;
  *) echo "bad MODEL=$MODEL"; exit 1 ;;
esac
# DATASET=<dir under $PROJ/data> overrides the per-model data root (e.g. DATASET=indibench_h5_full after the
# 2026-10-15 train-split repair). IWB_ALLOW_TIME_GAPS=1 lets the old gapped trees load.
[ -n "${DATASET:-}" ] && DATA=$PROJ/data/$DATASET
echo "DATA=$DATA IWB_ALLOW_TIME_GAPS=${IWB_ALLOW_TIME_GAPS:-unset}"
LR=${LR:-2e-4}          # peak lr (paper: 2e-4)
BS=${BS:-16}            # inputs per GPU per micro-batch
ACCUM=${ACCUM:-1}       # grad accumulation; effective batch = GPUs*BS*ACCUM (paper: 32)
EB=$((NGPU*BS*ACCUM))
case "$MODEL" in gc|gt|gt_crps|crps_v2|gt_era5land) [ "$ACCUM" -ge 1 ] && [ "$EB" -eq 32 ] || { echo "BS=$BS ACCUM=$ACCUM gives EB=$EB, not 32 on $NGPU GPUs"; exit 1; } ;; esac
EXTRA=""
case "$MODEL" in gc|gt|gt_crps|gt_era5land) EXTRA="--model.net.init_args.graph_dir_path=$GRAPH" ;; esac
case "$MODEL" in
  gc)      RUN_NAME=gc_baseline_bs${EB} ;;
  gt)      RUN_NAME=gt_baseline_bs${EB} ;;
  gt_crps) RUN_NAME=gt_crps_bs${EB} ;;
  gt_era5land) RUN_NAME=gt_era5land_bs${EB} ;;
  crps)    RUN_NAME=unet_crps_bs${EB} ;;
  *)       RUN_NAME=unet_${MODEL}_bs${EB} ;;   # baseline, era5land, crps_v2
esac
[ -n "${TAG:-}" ] && RUN_NAME=${RUN_NAME}_${TAG}
if [ "$TEST" = "1" ]; then
  RUN_NAME=${RUN_NAME}_speedtest_${SLURM_JOB_ID}
  export NCCL_DEBUG=INFO
  EXTRA="$EXTRA --trainer.max_epochs=1 --trainer.limit_train_batches=150 --trainer.limit_val_batches=10"
fi

source $PROJ/venv/bin/activate
export HDF5_USE_FILE_LOCKING=FALSE
export OMP_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd $PROJ/IndiaWeatherBench

echo "MODEL=$MODEL RUN_NAME=$RUN_NAME DATA=$DATA JOB=$SLURM_JOB_ID NODES=$SLURM_NNODES GPUS=$NGPU BS=$BS ACCUM=$ACCUM LR=$LR NODE=$(hostname) NODELIST=$SLURM_JOB_NODELIST START=$(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
[ "$TEST" = "1" ] && { while sleep 5; do echo "GPUMEM $(date +%T) $(nvidia-smi --query-gpu=memory.used --format=csv,noheader | tr "\n" " ")"; done & }

srun python train_boundary_forcing.py \
    --config $CONFIG \
    --trainer.default_root_dir=$RUN_ROOT \
    --trainer.logger.init_args.name=$RUN_NAME \
    --trainer.logger.init_args.project=india_benchmark_replication \
    --trainer.devices=2 \
    --trainer.num_nodes=$SLURM_NNODES \
    --data.root_dir=$DATA \
    --data.batch_size=$BS \
    --trainer.accumulate_grad_batches=$ACCUM \
    --data.num_workers=$WORKERS \
    --model.lr=$LR \
    $EXTRA ${OVERRIDES:-}

echo "END=$(date)"
