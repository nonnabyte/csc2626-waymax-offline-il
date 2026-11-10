#!/bin/bash
#SBATCH -p cpunodes
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 12:00:00
#SBATCH -J cpu
#SBATCH -o /w/20262/mnonna/logs/%x_%j.out
# Run one python script from src/ on a CPU node (diagnostics, tests).
# Usage: sbatch -J NAME jobs/cpu.sbatch SCRIPT.py [ARGS...]
source /w/20262/mnonna/env.sh ml
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
cd /w/20262/mnonna/csc2626/src
echo "commit $(git rev-parse --short HEAD)$(git diff --quiet -- . ../third_party ../jobs || echo -dirty) on $(hostname)"
python "$@" 2>&1 | grep --line-buffered -vE "hlo_lexer|cuInit|UserWarning"
