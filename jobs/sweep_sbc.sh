#!/bin/bash
# Step 3 strong-BC sweep: 6 augmentation configs x 1 seed at the frozen size, each trained
# like step2 bca (500 epochs, lr 1e-4) and evaluated closed-loop on val. Baseline: step2_bca_w256d4.
# Usage (from the repo root): bash jobs/sweep_sbc.sh [SEED]
S=${1:-0}; W=256; D=4
R=/w/20262/mnonna/ckpt/runs; O=/w/20262/mnonna/outputs/eval; V="--scenario_list ../splits/val.txt"
CONFIGS=(
  "c1 --ego_dropout 0.5"
  "c2 --perturb_prob 0.5 --perturb_lat 1.0 --perturb_yaw 0.1"
  "c3 --ego_dropout 0.5 --perturb_prob 0.5 --perturb_lat 1.0 --perturb_yaw 0.1"
  "c4 --ego_dropout 0.5 --perturb_prob 0.5 --perturb_lat 0.5 --perturb_yaw 0.05"
  "c5 --ego_dropout 0.5 --perturb_prob 0.5 --perturb_lat 2.0 --perturb_yaw 0.2"
  "c6 --ego_dropout 0.25 --perturb_prob 0.5 --perturb_lat 1.0 --perturb_yaw 0.1"
)
for c in "${CONFIGS[@]}"; do
  set -- $c; N=step3_sbc_$1_w${W}d${D}_s$S; shift
  j=$(sbatch -J $N jobs/train.sbatch sbc $S 500 1e-4 $N --width $W --depth $D "$@" | cut -d" " -f4)
  sbatch -J ev_$N --dependency=afterok:$j jobs/eval.sbatch cql $R/$N/model.pth $O/${N}_val.json $V \
    --state_stats $R/$N/state_stats_structured.pt --width $W --depth $D >/dev/null
  echo "$N train $j"
done
