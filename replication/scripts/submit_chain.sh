#!/bin/bash
# Submit N chained 12h jobs for one model; each resumes from last.ckpt.
# Usage: replication/scripts/submit_chain.sh MODEL N [extra sbatch args...]
#   e.g. replication/scripts/submit_chain.sh gt 4 --nodes=2 --constraint="[a100|a40]"
# BS/ACCUM/LR/TAG/OVERRIDES/WORKERS/TEST are taken from the calling environment (--export=ALL).
set -eu
MODEL=$1; N=${2:-4}; shift $(( $# > 1 ? 2 : 1 ))
DEP=""
for i in $(seq 1 "$N"); do
  JID=$(sbatch --parsable $DEP --job-name=iwb_${MODEL}${TAG:+_$TAG} --export=ALL,MODEL=$MODEL "$@" \
        /burg-archive/home/mck2199/ML-Project/replication/scripts/train_replication.sbatch)
  echo "submitted $JID (chain $i/$N)"
  DEP="--dependency=afterany:$JID"
done
