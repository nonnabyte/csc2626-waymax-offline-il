#!/bin/bash
#SBATCH -p gpunodes
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH -t 12:00:00
#SBATCH -J eval
#SBATCH -o /w/20262/mnonna/logs/%x_%j.out
# Closed-loop evaluation of one checkpoint on validation scenarios.
# Usage: sbatch jobs/eval.sbatch MODEL_TYPE CHECKPOINT OUTPUT_JSON [NUM_SCENARIOS]
source /w/20262/mnonna/env.sh ml
cd /w/20262/mnonna/csc2626/src
echo "commit $(git rev-parse --short HEAD)$(git diff --quiet || echo -dirty)"
time python evaluate.py --model_type "$1" --checkpoint_path "$2" --output_path "$3" \
  --num_scenarios "${4:--1}" 2>&1 | grep -vE "hlo_lexer|Reconstructing|Construction successful|Constructing|UserWarning|timestamp_micros"
