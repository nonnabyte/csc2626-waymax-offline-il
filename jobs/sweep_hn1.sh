#!/bin/bash
# Arm 3 hard-negative sweep, one-sided hinge (negatives.py, --hinge_side one): margin m x weight
# beta (6 configs, 1 seed) on the strong-BC base (ego dropout 0.5, 256x4), 500 epochs, lr 1e-4,
# evaluated closed-loop on val. Replaces sweep_hn.sh (two-sided hinge): there trained policies
# escaped the hinge by moving steering far past the negatives (diag_hinge.py: median |steer error|
# on val 0.054 for the base vs 0.22-0.80), since the relative hinge gradient (1/|delta|, ~50 for
# steering) dwarfs the raw-unit BC loss on steering; hence one-sided and much smaller beta.
# Base ego dropout P (default 1.0, the selected strong BC; first run on 0.5 named step3_hn1_*).
# Usage (from the repo root): bash jobs/sweep_hn1.sh [SEED] [NEGATIVES_DIR] [P]
S=${1:-0}; NEG=${2:-/w/20262/mnonna/outputs/negatives}; P=${3:-1.0}; W=256; D=4
TAG=hn1; [ "$P" != 0.5 ] && TAG=hn1p${P/./}
R=/w/20262/mnonna/ckpt/runs; O=/w/20262/mnonna/outputs/eval; V="--scenario_list ../splits/val.txt"
for m in 0.5 1.0; do
  for b in 0.001 0.003 0.01; do
    N=step3_${TAG}_m${m/./}_b${b/./}_w${W}d${D}_s$S
    j=$(sbatch -J $N jobs/train.sbatch hn $S 500 1e-4 $N --width $W --depth $D --ego_dropout $P \
        --negatives $NEG --hinge_side one --hinge_margin $m --hinge_weight $b | cut -d" " -f4)
    sbatch -J ev_$N --dependency=afterok:$j jobs/eval.sbatch cql $R/$N/model.pth $O/${N}_val.json $V \
      --state_stats $R/$N/state_stats_structured.pt --width $W --depth $D >/dev/null
    echo "$N train $j"
  done
done
