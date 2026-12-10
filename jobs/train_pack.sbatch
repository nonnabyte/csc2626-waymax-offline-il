#!/bin/bash
#SBATCH -p gpunodes
#SBATCH --gres=gpu:1
#SBATCH -c 12
#SBATCH --mem=100G
#SBATCH -t 3-00:00:00
#SBATCH -J pack
#SBATCH -o /w/20262/mnonna/logs/%x_%j.out
# Several train_fast.py runs sharing one GPU (the policies are small; one run uses ~30 GB of RAM, and only
# one GPU node has room for the 56 GB of train.sbatch at a time). LIST: one run per line, the arguments of
# train.sbatch (ALGO SEED EPOCHS LR RUN_NAME [EXTRA...]). Each run logs to logs/RUN_NAME_pack_JOBID.out.
# Usage: sbatch -J NAME jobs/train_pack.sbatch LIST
source /w/20262/mnonna/env.sh ml
cd /w/20262/mnonna/csc2626/src
LIST="$1"
# each run gets its share of the cores: unset, every process starts one thread per core of the node
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
echo "commit $(git rev-parse --short HEAD)$(git diff --quiet -- . ../third_party ../jobs || echo -dirty) on $(hostname)"; cat "$LIST"
while read -r line; do
  set -- $line
  ( python train_fast.py --algo "$1" --seed "$2" --epochs "$3" --lr "$4" --run_dir "/w/20262/mnonna/ckpt/runs/$5" "${@:6}" 2>&1 \
      | grep --line-buffered -vE "hlo_lexer|it/s\]$|s/it\]$" > "/w/20262/mnonna/logs/${5}_pack_${SLURM_JOB_ID}.out" ) < /dev/null &
done < "$LIST"
wait
