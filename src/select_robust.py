"""Selection robustness: val success (ego-masked eval) of every arm 3 / arm 4 / control sweep config
over seeds 0-2. The configs were selected on seed 0 only; this checks whether the pick holds on the
3-seed mean. Usage: python select_robust.py [EVAL_DIR]
"""
import glob, json, os, re, sys

import numpy as np

D = sys.argv[1] if len(sys.argv) > 1 else "/w/20262/mnonna/outputs/eval"
GROUPS = {"arm 3 (hard negatives)": "step3_hn1p10_", "arm 4 (BC + CQL)": "step3_bccql3p10_",
          "control (steer weight)": "step3_sbcsw"}
PICKED = {"step3_hn1p10_m10_b001_w256d4", "step3_bccql3p10_a10_bw100_w256d4", "step3_sbcsw100_drop10_w256d4"}


def success(path):
    rows = json.load(open(path))["per_scenario_results"]
    assert len(rows) == 2000, path
    return 100 * np.mean(["error" not in r and r["goal_completed"] and not r["collided"] and not r["off_road"]
                          for r in rows])


for group, prefix in GROUPS.items():
    cfgs = sorted({re.sub(r"_s\d+_val_egomean\.json$", "", os.path.basename(p))
                   for p in glob.glob(os.path.join(D, prefix + "*_val_egomean.json"))})
    table = []
    for c in cfgs:
        s = [success(os.path.join(D, f"{c}_s{k}_val_egomean.json")) for k in range(3)]
        table.append((np.mean(s), c, s))
    best0 = max(table, key=lambda t: t[2][0])[1]
    print(group)
    for m, c, s in sorted(table, reverse=True):
        print(f"  {c:36s} seeds " + " ".join(f"{x:5.1f}" for x in s) + f"  mean {m:5.1f} sd {np.std(s, ddof=1):4.2f}"
              + ("  <- used" if c in PICKED else "") + ("  (best on seed 0)" if c == best0 else ""))
    print()
