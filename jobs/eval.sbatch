#!/bin/bash
#SBATCH -p cpunodes
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 12:00:00
#SBATCH -J eval
#SBATCH -o /w/20262/mnonna/logs/%x_%j.out
# Closed-loop evaluation of one checkpoint, CPU only (deterministic; GPU policy inference
# makes rollouts irreproducible, see src/evaluate.py).
# Usage: sbatch jobs/eval.sbatch MODEL_TYPE CHECKPOINT OUTPUT_JSON [EXTRA evaluate.py ARGS...]
#   e.g. sbatch jobs/eval.sbatch bcs CKPT out.json --scenario_list ../splits/test.txt
source /w/20262/mnonna/env.sh ml
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
cd /w/20262/mnonna/csc2626/src
echo "commit $(git rev-parse --short HEAD)$(git diff --quiet -- . ../third_party ../jobs || echo -dirty)"
time python evaluate.py --model_type "$1" --checkpoint_path "$2" --output_path "$3" "${@:4}" 2>&1 \
  | grep -vE "hlo_lexer|cuInit|Reconstructing|Construction successful|Constructing|UserWarning|timestamp_micros"
