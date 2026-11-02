#!/bin/bash
#SBATCH -p gpunodes
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 3-00:00:00
#SBATCH -J train
#SBATCH -o /w/20262/mnonna/logs/%x_%j.out
# Train one policy from scratch into /w/20262/mnonna/ckpt/runs/RUN_NAME.
# Usage: sbatch -J NAME jobs/train.sbatch ALGO SEED EPOCHS LR RUN_NAME
source /w/20262/mnonna/env.sh ml
cd /w/20262/mnonna/csc2626/src
echo "commit $(git rev-parse --short HEAD)$(git diff --quiet -- . ../third_party ../jobs || echo -dirty) on $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python train.py --algo "$1" --seed "$2" --epochs "$3" --lr "$4" --run_dir "/w/20262/mnonna/ckpt/runs/$5" 2>&1 \
  | grep --line-buffered -vE "hlo_lexer|it/s\]$|s/it\]$"
