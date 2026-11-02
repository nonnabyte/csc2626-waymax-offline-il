#!/bin/bash
#SBATCH -p cpunodes
#SBATCH -c 16
#SBATCH --mem=48G
#SBATCH -t 06:00:00
#SBATCH -J parse_womd
#SBATCH -o /w/20262/mnonna/logs/%x_%j.out
# Parse all WOMD shards to .npz under ~/WaymoOfflineAgent/data (-> /w/158/mnonna/worl_data).
# Rerunnable: finished shards are skipped. Upstream logs failed shards as "WARNING: Failed".
source /w/20262/mnonna/env.sh ml
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu
cd /w/20262/mnonna/csc2626/src
python parse_womd.py "$@"
du -sh ~/WaymoOfflineAgent/data/processed_*/
