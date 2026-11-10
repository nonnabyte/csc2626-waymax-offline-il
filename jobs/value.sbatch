#!/bin/bash
#SBATCH -p gpunodes
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=56G
#SBATCH -t 12:00:00
#SBATCH -J value
#SBATCH -o /w/20262/mnonna/logs/%x_%j.out
# Arm 5 value fit + advantages (src/train_value.py). --mem as train.sbatch (packed train in RAM).
# Usage: sbatch jobs/value.sbatch OUT_DIR [EXTRA train_value.py ARGS...]
source /w/20262/mnonna/env.sh ml
cd /w/20262/mnonna/csc2626/src
echo "commit $(git rev-parse --short HEAD)$(git diff --quiet -- . ../third_party ../jobs || echo -dirty) on $(hostname)"
python train_value.py --out "$1" "${@:2}" 2>&1 | grep --line-buffered -vE "hlo_lexer"
