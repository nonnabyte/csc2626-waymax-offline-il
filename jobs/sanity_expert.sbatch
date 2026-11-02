#!/bin/bash
#SBATCH -p gpunodes
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH -t 01:00:00
#SBATCH -J sanity_expert
#SBATCH -o /w/20262/mnonna/logs/%x_%j.out
source /w/20262/mnonna/env.sh ml
cd /w/20262/mnonna/csc2626/src
python sanity_expert.py --scenario_dir "$W/outputs/smoke/npz" --num 50 \
  --out "$W/outputs/smoke/expert_sanity.csv" 2>&1 | grep -vE "Reconstructing|Construction successful"
