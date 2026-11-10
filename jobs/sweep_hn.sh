#!/bin/bash
# Arm 3 hard-negative sweep: hinge margin m x weight beta (6 configs, 1 seed) on the strong-BC
# base (ego dropout 0.5, 256x4), each trained like the sbc sweep (500 epochs, lr 1e-4) and
# evaluated closed-loop on val. Baseline: step3_sbc_c1_w256d4. Needs the mined negatives.
# Usage (from the repo root): bash jobs/sweep_hn.sh [SEED] [NEGATIVES_DIR]
S=${1:-0}; NEG=${2:-/w/20262/mnonna/outputs/negatives}; W=256; D=4
R=/w/20262/mnonna/ckpt/runs; O=/w/20262/mnonna/outputs/eval; V="--scenario_list ../splits/val.txt"
for m in 0.5 1.0 1.5; do
  for b in 0.03 0.3; do
    N=step3_hn_m${m/./}_b${b/./}_w${W}d${D}_s$S
    j=$(sbatch -J $N jobs/train.sbatch hn $S 500 1e-4 $N --width $W --depth $D --ego_dropout 0.5 \
        --negatives $NEG --hinge_margin $m --hinge_weight $b | cut -d" " -f4)
    sbatch -J ev_$N --dependency=afterok:$j jobs/eval.sbatch cql $R/$N/model.pth $O/${N}_val.json $V \
      --state_stats $R/$N/state_stats_structured.pt --width $W --depth $D >/dev/null
    echo "$N train $j"
  done
done
