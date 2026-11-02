#!/bin/bash
#SBATCH -p cpunodes
#SBATCH -c 16
#SBATCH --mem=32G
#SBATCH -t 06:00:00
#SBATCH -J pack
#SBATCH -o /w/20262/mnonna/logs/%x_%j.out
# Pack a preprocessed format/split into flat arrays for train_fast.py.
# Usage: sbatch jobs/pack.sbatch {cql,bcs} {train,val}
source /w/20262/mnonna/env.sh ml
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu
cd /w/20262/mnonna/csc2626/src
echo "commit $(git rev-parse --short HEAD)"
python pack_data.py --format "$1" --split "$2" 2>&1 | grep -vE "cuInit|absl::"
