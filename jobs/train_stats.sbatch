#!/bin/bash
#SBATCH -p cpunodes
#SBATCH -c 16
#SBATCH --mem=48G
#SBATCH -t 06:00:00
#SBATCH -J train_stats
#SBATCH -o /w/20262/mnonna/logs/%x_%j.out
# Recompute BC action weights and CQL state stats from our training data (after preprocessing).
source /w/20262/mnonna/env.sh ml
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu
cd /w/20262/mnonna/csc2626/src
echo "commit $(git rev-parse --short HEAD)"
python compute_train_stats.py --out /w/20262/mnonna/ckpt/derived 2>&1 | grep -vE "cuInit|absl::|it/s\]$"
