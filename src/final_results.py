"""Final phase: test-set results of each arm's selected config over seeds 0-4.

Per run, success is recomputed from the per-scenario results (goal reached, no collision, no
off-road; scenarios with errors count as failures) and the scenario set is checked against
splits/test.txt. Per arm: mean and sd over seeds, and the 95% t interval of the mean.
Comparisons A - B (difference of seed-mean success):
  welch      seeds as the units (n=5 per arm unless noted), Welch t-test; ignores which scenarios
  bootstrap  95% percentile interval resampling seeds within each arm and test scenarios
             jointly for both arms (paired over scenarios), 10000 draws

Usage: python final_results.py [EVAL_DIR] [TAG] [SPLIT]   (SPLIT test (default) or test2)
  TAG (e.g. egomean, idm) reads RUN_test_TAG.json; runs without that file (arm 1 for egomean:
  no ego dropout, so its evaluation is unchanged) fall back to RUN_test.json and are marked *.
"""
import json, os, sys

import numpy as np
from scipy import stats

D = sys.argv[1] if len(sys.argv) > 1 else "/w/20262/mnonna/outputs/eval"
TAG = sys.argv[2] if len(sys.argv) > 2 else None
NAME = sys.argv[3] if len(sys.argv) > 3 else "test"  # split: test, or test2 (second held-out set)
FALLBACK = set()
SPLIT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "splits", NAME + ".txt")
ARMS = {  # selected configs (select_configs.py on val); jobs/final_seeds.py runs them
    "1 BC": "step2_bca_w256d4",
    "2 strong BC": "step3_sbc_drop10_w256d4",
    # re-selected under the ego-masked val eval (jobs/validation.py seeds); first selection kept below
    "3 hard negatives": "step3_hn1p10_m10_b001_w256d4",
    "3 hn (1st select)": "step3_hn1p10_m05_b001_w256d4",
    "4 strong BC + CQL": "step3_bccql3p10_a10_bw100_w256d4",
    "ctl steer x100": "step3_sbcsw100_drop10_w256d4",
    # no oracle route (train_fast --drop_route, evaluate --route mean); arm 3 = 1st selection
    "2 no route": "step4_sbc_drop10_w256d4_noroute",
    "3 no route": "step4_hn1p10_m05_b001_w256d4_noroute",
    "4 no route": "step4_bccql3p10_a10_bw100_w256d4_noroute",
    # second validation round (jobs/validation2.py)
    "3 no route (m10)": "step4_hn1p10_m10_b001_w256d4_noroute",
    "4 without RL": "step4_bccql3p10_a10_bw100_w256d4_norl",  # --rl_weight 0: same trainer, BC term only
    "4 w/o RL no route": "step4_bccql3p10_a10_bw100_w256d4_norl_noroute",
    "2 no route/goal": "step4_sbc_drop10_w256d4_nogoal",
    "3 no route/goal": "step4_hn1p10_m10_b001_w256d4_nogoal",
    "4 no route/goal": "step4_bccql3p10_a10_bw100_w256d4_nogoal",
    "2 (10 seeds)": ("step3_sbc_drop10_w256d4", range(10)),
    "ctl (10 seeds)": ("step3_sbcsw100_drop10_w256d4", range(10)),
    # post-hoc diagnostics (validation2.py lr / bcloss): learning-rate swap, arm 2 with arm 4's BC term
    "2 lr 3e-5": "step4_sbc_drop10_w256d4_lr3e5",
    "3 lr 3e-5": "step4_hn1p10_m10_b001_w256d4_lr3e5",
    "ctl lr 3e-5": "step4_sbcsw100_drop10_w256d4_lr3e5",
    "4 w/o RL lr 1e-4": "step4_bccql3p10_a10_bw100_w256d4_norl_lr1e4",
    "2 unweighted loss": "step4_sbc_drop10_w256d4_normloss",
    # final batch (validation2.py bcloss2 / hnnorm). hn config selected on val seed 0 (99.0, best of 6)
    "2 unw. no route": "step4_sbc_drop10_w256d4_normloss_noroute",
    "2 unw. phys units": "step4_sbc_drop10_w256d4_physloss",  # no rarity weights, original accel/steer balance
    "3 hn on unweighted": "step4_hn1p10_m10_nb10_w256d4_normloss",
    # closing the limits (validation2.py close): other network sizes
    "2 weighted 256x2": "step5_sbc_drop10_w256d2", "2 unweighted 256x2": "step5_sbc_drop10_w256d2_normloss",
    "2 weighted 512x4": "step5_sbc_drop10_w512d4", "2 unweighted 512x4": "step5_sbc_drop10_w512d4_normloss",
    # arm 5, AWR on the unweighted BC; temperature 0.25 selected on val seed 0 (98.6, best of 6)
    "5 AWR on unweighted": "step5_awr_t025_w256d4_normloss",
}
SEEDS = range(5)
COMPARE = [("2 strong BC", "1 BC"), ("3 hard negatives", "2 strong BC"), ("4 strong BC + CQL", "2 strong BC"),
           ("ctl steer x100", "2 strong BC"), ("3 hard negatives", "ctl steer x100"),
           ("4 strong BC + CQL", "ctl steer x100"), ("3 hard negatives", "4 strong BC + CQL"),
           ("3 hard negatives", "3 hn (1st select)"), ("3 no route", "2 no route"), ("4 no route", "2 no route"),
           ("4 no route", "3 no route"),
           ("4 without RL", "4 strong BC + CQL"), ("4 without RL", "3 hard negatives"),
           ("4 without RL", "2 strong BC"), ("4 w/o RL no route", "4 no route"),
           ("3 no route (m10)", "2 no route"), ("4 no route", "3 no route (m10)"),
           ("3 no route/goal", "2 no route/goal"), ("3 no route/goal", "4 no route/goal"),
           ("ctl (10 seeds)", "2 (10 seeds)"),
           ("2 unweighted loss", "2 strong BC"), ("2 unweighted loss", "4 without RL"),
           ("2 unweighted loss", "3 hard negatives"), ("2 unweighted loss", "4 strong BC + CQL"),
           ("4 w/o RL lr 1e-4", "4 without RL"), ("2 lr 3e-5", "2 strong BC"), ("3 lr 3e-5", "3 hard negatives"),
           ("3 hn on unweighted", "2 unweighted loss"), ("2 unw. phys units", "2 strong BC"),
           ("2 unweighted loss", "2 unw. phys units"), ("2 unw. no route", "2 no route"),
           ("2 unw. no route", "4 no route"),
           ("2 unweighted 256x2", "2 weighted 256x2"), ("2 unweighted 512x4", "2 weighted 512x4"),
           ("5 AWR on unweighted", "2 unweighted loss")]
METRICS = ("collided", "off_road", "goal_completed")


def load(run, ids):
    path = os.path.join(D, f"{run}_{NAME}.json")
    if TAG:
        tagged = os.path.join(D, f"{run}_{NAME}_{TAG}.json")
        if os.path.exists(tagged):
            path = tagged
        elif TAG == "egomean" and os.path.exists(path):
            FALLBACK.add(run)
        else:
            return None
    if not os.path.exists(path):
        return None
    rows = {r["scenario_id"]: r for r in json.load(open(path))["per_scenario_results"]}
    assert set(rows) == set(ids), f"{run}: scenarios differ from the test split"
    ok = lambda r: "error" not in r and r["goal_completed"] and not r["collided"] and not r["off_road"]
    err = sum("error" in r for r in rows.values())
    return (np.array([ok(rows[i]) for i in ids], float),
            {k: np.mean([rows[i].get(k, False) for i in ids]) for k in METRICS}, err)


def main():
    ids = [l.strip() for l in open(SPLIT) if l.strip()]
    assert len(ids) == len(set(ids)) == 1000
    S = {}
    print(f"test split: {len(ids)} scenarios\n")
    for arm, base in ARMS.items():
        base, seeds = base if isinstance(base, tuple) else (base, SEEDS)
        runs = [load(f"{base}_s{s}", ids) for s in seeds]
        done = [r for r in runs if r is not None]
        if not done:
            print(f"{arm:20s} no results yet"); continue
        succ = np.array([100 * r[0].mean() for r in done])
        line = f"{arm:20s} seeds " + " ".join(f"{100 * r[0].mean():5.1f}" if r is not None else "  -  " for r in runs)
        if len(done) > 1:
            h = stats.t.ppf(0.975, len(done) - 1) * succ.std(ddof=1) / np.sqrt(len(done))
            line += f"  mean {succ.mean():5.1f} sd {succ.std(ddof=1):4.2f} (95% CI ±{h:.1f})"
        line += "  " + "  ".join(f"{k} {100 * np.mean([r[1][k] for r in done]):5.1f}" for k in METRICS)
        err = sum(r[2] for r in done)
        print(line + (f"  ERRORS {err}" if err else "") + (f"  [{len(done)}/{len(seeds)} seeds]" if len(done) < len(seeds) else ""))
        S[arm] = np.stack([r[0] for r in done])
        if any(f"{base}_s{s}" in FALLBACK for s in seeds):
            print(21 * chr(32) + f"* untagged evals (unaffected by {TAG})")

    rng = np.random.default_rng(0)
    B = 10000
    W = rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=B).T / len(ids)  # scenario weights, shared
    print("\ncomparison (A - B, success points)        diff   welch p   bootstrap 95% CI")
    for a, b in COMPARE:
        if a not in S or b not in S:
            continue
        sa, sb = 100 * S[a].mean(1), 100 * S[b].mean(1)
        p = stats.ttest_ind(sa, sb, equal_var=False).pvalue if min(len(sa), len(sb)) > 1 else float("nan")
        boot = []
        for M in (S[a], S[b]):
            per_seed = 100 * M @ W  # (seeds, B)
            pick = rng.integers(len(M), size=(B, len(M)))
            boot.append(per_seed[pick, np.arange(B)[:, None]].mean(1))
        d = boot[0] - boot[1]
        lo, hi = np.percentile(d, [2.5, 97.5])
        print(f"  {a:18s} - {b:18s} {sa.mean() - sb.mean():+5.1f}   {p:7.4f}   [{lo:+5.1f}, {hi:+5.1f}]")


if __name__ == "__main__":
    main()
