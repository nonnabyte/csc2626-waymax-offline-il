#!/bin/bash
# Arm 4 strong BC + CQL sweep: CQL alpha x learning rate (6 configs, 1 seed), TD3+BC actor loss
# (bc_q_weight 2.5) on ego-dropout states (0.5), 256x4, 500 epochs like the BC arms; best val
# BC-loss checkpoint evaluated closed-loop on val.
# Usage (from the repo root): bash jobs/sweep_bccql.sh [SEED]
S=${1:-0}; W=256; D=4; TAG=${2:-bccql2}  # bccql2: lambda on the Q term only (bccql.py)
R=/w/20262/mnonna/ckpt/runs; O=/w/20262/mnonna/outputs/eval; V="--scenario_list ../splits/val.txt"
for a in 1 5 10; do
  for lr in 3e-5 1e-4; do
    N=step3_${TAG}_a${a}_lr${lr/-/}_w${W}d${D}_s$S
    j=$(sbatch -J $N jobs/train.sbatch bccql $S 500 $lr $N --width $W --depth $D --ego_dropout 0.5 \
        --cql_alpha $a --bc_q_weight 2.5 | cut -d" " -f4)
    sbatch -J ev_$N --dependency=afterok:$j jobs/eval.sbatch cql $R/$N/model.pth $O/${N}_val.json $V \
      --state_stats $R/$N/state_stats_structured.pt --width $W --depth $D >/dev/null
    echo "$N train $j"
  done
done
