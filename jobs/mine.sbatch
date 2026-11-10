#!/bin/bash
#SBATCH -p cpunodes
#SBATCH -c 2
#SBATCH --mem=8G
#SBATCH -t 12:00:00
#SBATCH -J mine
#SBATCH -o /w/20262/mnonna/logs/%x_%j.out
# Arm 3 negative mining (src/mine_negatives.py), one shard, CPU only.
# Usage: sbatch --array=0-39 jobs/mine.sbatch OUT_DIR NUM_SCENARIOS NUM_SHARDS
source /w/20262/mnonna/env.sh ml
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
cd /w/20262/mnonna/csc2626/src
echo "commit $(git rev-parse --short HEAD)$(git diff --quiet -- . ../third_party ../jobs || echo -dirty)"
python mine_negatives.py --out "$1" --num_scenarios "$2" --num_shards "$3" --shard $SLURM_ARRAY_TASK_ID 2>&1 \
  | grep -vE "hlo_lexer|cuInit|Reconstructing|Construction successful|Constructing|UserWarning|timestamp_micros"
