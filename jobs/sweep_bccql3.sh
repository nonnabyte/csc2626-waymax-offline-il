#!/bin/bash
# Arm 4 strong BC + CQL sweep, bc_mode fixed (bccql.py): upstream SAC actor loss + bc_weight * BC.
# CQL alpha x BC weight (6 configs, 1 seed), lr 3e-5, ego-dropout states (0.5), 256x4, 500 epochs
# like the BC arms; best val BC-loss checkpoint evaluated closed-loop on val.
# (bccql2, TD3+BC lambda = 2.5 / mean|Q|, diverged: Q -> -500 by epoch 100. Fixed-mode probes at
# alpha 5 stayed bounded, Q +25 -> -17 by epoch 100, like upstream CQL; lr 1e-4 diverged faster in bccql2.)
# Base ego dropout P (default 1.0, the selected strong BC). The first run (P 0.5, named step3_bccql3_*)
# swept bc_weight {1, 10}: 10 won at every alpha and the actor gradient of the BC term was ~1% of
# the RL term's at bc_weight 10, hence {10, 100} on P 1.0.
# Usage (from the repo root): bash jobs/sweep_bccql3.sh [SEED] [P]
S=${1:-0}; P=${2:-1.0}; W=256; D=4; LR=3e-5
TAG=bccql3; BWS="1 10"; [ "$P" != 0.5 ] && { TAG=bccql3p${P/./}; BWS="10 100"; }
R=/w/20262/mnonna/ckpt/runs; O=/w/20262/mnonna/outputs/eval; V="--scenario_list ../splits/val.txt"
for a in 1 5 10; do
  for bw in $BWS; do
    N=step3_${TAG}_a${a}_bw${bw}_w${W}d${D}_s$S
    j=$(sbatch -J $N jobs/train.sbatch bccql $S 500 $LR $N --width $W --depth $D --ego_dropout $P \
        --cql_alpha $a --bc_mode fixed --bc_weight $bw | cut -d" " -f4)
    sbatch -J ev_$N --dependency=afterok:$j jobs/eval.sbatch cql $R/$N/model.pth $O/${N}_val.json $V \
      --state_stats $R/$N/state_stats_structured.pt --width $W --depth $D >/dev/null
    echo "$N train $j"
  done
done
