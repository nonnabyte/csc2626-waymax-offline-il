#!/bin/bash
#SBATCH -p gpunodes
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=56G
#SBATCH -t 3-00:00:00
#SBATCH -J train
#SBATCH -o /w/20262/mnonna/logs/%x_%j.out
# Train one policy from scratch into /w/20262/mnonna/ckpt/runs/RUN_NAME.
# --mem keeps it on the 120 GB nodes: train_fast.py holds the packed training set in RAM.
# Usage: sbatch -J NAME jobs/train.sbatch ALGO SEED EPOCHS LR RUN_NAME [--upstream | EXTRA train_fast.py ARGS...]
#   --upstream runs the paper's own trainer (train.py) instead of train_fast.py.
#   e.g. sbatch jobs/train.sbatch cql 0 47 3e-5 NAME --width 512 --depth 2
source /w/20262/mnonna/env.sh ml
cd /w/20262/mnonna/csc2626/src
echo "commit $(git rev-parse --short HEAD)$(git diff --quiet -- . ../third_party ../jobs || echo -dirty) on $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
TRAINER=train_fast.py; EXTRA=("${@:6}")
[ "$6" = --upstream ] && { TRAINER=train.py; EXTRA=(); }
python $TRAINER --algo "$1" --seed "$2" --epochs "$3" --lr "$4" --run_dir "/w/20262/mnonna/ckpt/runs/$5" "${EXTRA[@]}" 2>&1 \
  | grep --line-buffered -vE "hlo_lexer|it/s\]$|s/it\]$"
