#!/bin/bash
# Arm 5 AWR sweep: temperature tau (units of std A; 6 configs, 1 seed), weights clipped at 20,
# on the strong-BC base (ego dropout 0.5, 256x4), 500 epochs, lr 1e-4; val closed-loop eval.
# Needs the advantages from jobs/value.sbatch.
# Usage (from the repo root): bash jobs/sweep_awr.sh [SEED] [ADVANTAGES_DIR]
S=${1:-0}; ADV=${2:-/w/20262/mnonna/ckpt/derived/value_w256d4}; W=256; D=4
R=/w/20262/mnonna/ckpt/runs; O=/w/20262/mnonna/outputs/eval; V="--scenario_list ../splits/val.txt"
for tau in 0.25 0.5 1 2 4 8; do
  N=step3_awr_t${tau/./}_w${W}d${D}_s$S
  j=$(sbatch -J $N jobs/train.sbatch awr $S 500 1e-4 $N --width $W --depth $D --ego_dropout 0.5 \
      --advantages $ADV --awr_tau $tau --awr_max_weight 20 | cut -d" " -f4)
  sbatch -J ev_$N --dependency=afterok:$j jobs/eval.sbatch cql $R/$N/model.pth $O/${N}_val.json $V \
    --state_stats $R/$N/state_stats_structured.pt --width $W --depth $D >/dev/null
  echo "$N train $j"
done
