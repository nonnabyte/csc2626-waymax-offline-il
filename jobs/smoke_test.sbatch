#!/bin/bash
#SBATCH -p gpunodes
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH -t 00:45:00
#SBATCH -J smoke
#SBATCH -o /w/20262/mnonna/logs/%x_%j.out
source /w/20262/mnonna/env.sh ml
set -x
nvidia-smi --query-gpu=name,memory.total --format=csv
SMOKE=$W/outputs/smoke
rm -rf "$SMOKE"; mkdir -p "$SMOKE/npz"
cd "$W/csc2626/third_party/WaymoOfflineRL"

# 1) Parse one validation shard with the repo's parser worker
time python - "$WOMD_RAW/validation/validation.tfrecord-00000-of-00150" "$SMOKE/npz" <<'EOF'
import sys
from src.stage_1_parsing.parser_scenarios import process_single_file
process_single_file((sys.argv[1], sys.argv[2]))
EOF
echo "parsed: $(ls "$SMOKE/npz" | wc -l) scenarios, $(du -sh "$SMOKE/npz" | cut -f1)"

# 2) Closed-loop eval of the published MLP BC (v2) on 5 scenarios
time python -m src.stage_4_evaluation.run_evaluation --model_type bcs \
  --checkpoint_path $HOME/WaymoOfflineAgent/models/bc_structured_policy_v2.pth --scenario_dir "$SMOKE/npz" \
  --output_path "$SMOKE/bcs_smoke.json" --num_scenarios 5
head -c 1500 "$SMOKE/bcs_smoke.json"
