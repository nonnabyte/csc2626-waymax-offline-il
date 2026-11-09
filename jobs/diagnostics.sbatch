#!/bin/bash
#SBATCH -p cpunodes
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 12:00:00
#SBATCH -J diag
#SBATCH -o /w/20262/mnonna/logs/%x_%j.out
# Rollout diagnostics (src/rollout_diagnostics.py) for one policy.py checkpoint, CPU only like eval.sbatch.
# Usage: sbatch jobs/diagnostics.sbatch RUN_NAME OUT_CSV [EXTRA rollout_diagnostics.py ARGS...]
#   e.g. sbatch jobs/diagnostics.sbatch step2_bca_w256d4_s0 out.csv --width 256 --depth 4 --scenario_list ../splits/val.txt
source /w/20262/mnonna/env.sh ml
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
cd /w/20262/mnonna/csc2626/src
echo "commit $(git rev-parse --short HEAD)$(git diff --quiet -- . ../third_party ../jobs || echo -dirty)"
R=/w/20262/mnonna/ckpt/runs/$1
time python rollout_diagnostics.py --checkpoint_path $R/model.pth --state_stats $R/state_stats_structured.pt \
  --out "$2" "${@:3}" 2>&1 | grep -vE "hlo_lexer|cuInit|Reconstructing|Construction successful|Constructing|UserWarning|timestamp_micros"
