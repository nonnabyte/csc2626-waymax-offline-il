"""Per-arm sweep selection on the val split (closed-loop success, off-road counted as failure).

For each arm, every val eval JSON matching its run-name pattern is read (per-scenario results,
recomputed, scenarios with errors count as failures) and the configs are ranked by success.
The selected config is the best one; a 95% Wilson interval and the paired difference to the
runner-up (same 2,000 scenarios) show whether the choice is clear.

Usage: python select_configs.py [EVAL_DIR]
"""
import glob, json, os, re, sys

import numpy as np

D = sys.argv[1] if len(sys.argv) > 1 else "/w/20262/mnonna/outputs/eval"
ARMS = {
    "1 BC (shared actor)": r"step2_bca_w256d4_s0_val",
    # the 6-config sweep, with c6 (7.9%) replaced by ego dropout 1.0; the other drop* runs are ablations
    "2 strong BC": r"step3_sbc_(c[1-5]|drop10)_w256d4_s0_val",
    "3 hard negatives": r"step3_hn1p10_.*_s0_val",  # one-sided hinge on the p=1.0 base (step3_hn_*: two-sided; step3_hn1_*: p=0.5)
    "4 strong BC + CQL": r"step3_bccql3p10_.*_s0_val",  # bc_mode fixed on the p=1.0 base (bccql v1/bccql2 diverged; step3_bccql3_*: p=0.5)
    "5 AWR": r"step3_awr_.*_s0_val",
}


def outcomes(path):
    rows = json.load(open(path))["per_scenario_results"]
    ok = lambda r: "error" not in r and r["goal_completed"] and not r["collided"] and not r["off_road"]
    return {r["scenario_id"]: ok(r) for r in rows}, {k: np.mean([r.get(k, False) for r in rows]) for k in ("collided", "off_road", "goal_completed")}, sum("error" in r for r in rows)


def wilson(k, n, z=1.96):
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def main():
    files = sorted(glob.glob(os.path.join(D, "*_val.json")))
    for arm, pat in ARMS.items():
        runs = [f for f in files if re.fullmatch(pat, os.path.basename(f)[:-5])]
        if not runs:
            print(f"\n== arm {arm}: no results yet"); continue
        res = []
        for f in runs:
            o, m, err = outcomes(f)
            res.append((np.mean(list(o.values())), os.path.basename(f)[:-9], o, m, err))
        res.sort(key=lambda r: -r[0])
        print(f"\n== arm {arm}: {len(res)} configs")
        for s, name, o, m, err in res:
            lo, hi = wilson(sum(o.values()), len(o))
            print(f"  {name:38s} success {100 * s:5.1f} [{100 * lo:4.1f}, {100 * hi:4.1f}]  coll {100 * m['collided']:5.1f}  "
                  f"off {100 * m['off_road']:5.1f}  goal {100 * m['goal_completed']:5.1f}  n={len(o)}" + (f"  errors={err}" if err else ""))
        if len(res) > 1:
            (s1, n1, o1, _, _), (s2, n2, o2, _, _) = res[0], res[1]
            ids = sorted(set(o1) & set(o2))
            d = np.array([o1[i] for i in ids], float) - np.array([o2[i] for i in ids], float)
            se = d.std(ddof=1) / np.sqrt(len(d))
            print(f"  selected: {n1}  (vs runner-up {n2}: {100 * d.mean():+.1f} pts, paired 95% CI ±{196 * se:.1f})")
        else:
            print(f"  selected: {res[0][1]}")


if __name__ == "__main__":
    main()
