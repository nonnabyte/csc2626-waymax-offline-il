#!/bin/bash
#SBATCH -p gpunodes
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 1-00:00:00
#SBATCH -J verify
#SBATCH -o /w/20262/mnonna/logs/%x_%j.out
# Upstream trainer vs train_fast.py on the same 20k-scenario subset (one run per job).
# Usage: sbatch -J NAME jobs/verify_trainers.sbatch {up,fast} {bcs,cql} LR
source /w/20262/mnonna/env.sh ml
cd /w/20262/mnonna/csc2626/src
V=/w/20262/mnonna/ckpt/verify; D=/w/20262/mnonna/ckpt/derived_released_smoke
echo "commit $(git rev-parse --short HEAD) on $(hostname)"
if [ "$1" = up ]; then
  python train.py --algo "$2" --seed 0 --epochs 30 --lr "$3" --derived $D --train_dir $V/cql20k_links \
    --run_dir $V/up_$2 2>&1 | grep -vE "it/s\]|s/it\]|hlo_lexer"
else
  python train_fast.py --algo "$2" --seed 0 --epochs 30 --lr "$3" --derived $D --train_data $V/packed_cql20k \
    --run_dir $V/fast_$2
fi
