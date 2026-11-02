#!/bin/bash
#SBATCH -p cpunodes
#SBATCH -c 16
#SBATCH --mem=64G
#SBATCH -t 1-00:00:00
#SBATCH -J preprocess
#SBATCH -o /w/20262/mnonna/logs/%x_%j.out
# Build training inputs from parsed .npz (outputs under ~/WaymoOfflineAgent/data -> /w/158).
# Usage: sbatch jobs/preprocess.sbatch {bcs,cql}   (rerunnable: finished scenarios are skipped)
source /w/20262/mnonna/env.sh ml
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu
cd /w/20262/mnonna/csc2626/src
echo "commit $(git rev-parse --short HEAD) stage $1"
python preprocess.py --stage "$1" 2>&1 | grep -vE "cuInit|absl::InitializeLog|hlo_lexer"
du -sh ~/WaymoOfflineAgent/data/*/ 2>/dev/null
