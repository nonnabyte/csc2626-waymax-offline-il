"""Report revision: the missing cell of the 2x2 of the two BC fixes (ego history x loss), MLP, path-only route.

Arrival and success (mean +- s.d. over 5 seeds, test and test2) for the four cells, outcome breakdown and
moving / stationary split for the new cell, and the paired statistics of spatial_results.py (Welch, seed x
scenario bootstrap, exact McNemar on the seed majority) for each fix with the other one off and on.
Usage: python cell_results.py
"""
import json, os, sys
import numpy as np
from scipy import stats
sys.argv = sys.argv[:1] + ["/w/20262/mnonna/outputs/eval", "tuned"]
E = "/w/20262/mnonna/outputs/eval"
CELLS = {"ego history, weighted": "step7_bca_w256d4_spatial_lr1e3", "ego history, unweighted": "step10_sbc_drop00_w256d4_normloss_spatial_lr3e4",
         "dropout, weighted": "step7_sbc_drop10_w256d4_spatial_lr3e4", "dropout, unweighted": "step7_sbc_drop10_w256d4_normloss_spatial_lr3e4"}


def load(prefix, split, metric):
    out = []
    for s in range(5):
        r = json.load(open(f"{E}/{prefix}_s{s}_{split}_spatial.json"))["per_scenario_results"]
        r = sorted(r, key=lambda x: x["scenario_id"]); assert len(r) == 1000 and not any("error" in x for x in r)
        ok = np.array([not x["collided"] and not x["off_road"] for x in r])
        goal = np.array([x["goal_completed"] for x in r])
        st = np.array([x.get("route_progress") is None for x in r])
        prog = np.array([x["route_progress"] if x.get("route_progress") is not None else 0.0 for x in r])
        out.append(ok & (goal if metric == "success" else np.where(st, goal, prog >= 0.9)))
    return np.array(out, float)


for split in ("test", "test2"):
    print(f"== {split}")
    A = {k: load(p, split, "arrival") for k, p in CELLS.items()}
    for k, p in CELLS.items():
        a, s = 100 * A[k].mean(1), 100 * load(p, split, "success").mean(1)
        print(f"  {k:26s} arrival {a.mean():5.1f} +- {a.std(ddof=1):4.1f}  success {s.mean():5.1f} +- {s.std(ddof=1):4.1f}   seeds {np.round(a, 1)}")
    rng = np.random.default_rng(0)
    for name, a, b in (("dropout | weighted", "dropout, weighted", "ego history, weighted"), ("dropout | unweighted", "dropout, unweighted", "ego history, unweighted"),
                       ("unweighted | ego history", "ego history, unweighted", "ego history, weighted"), ("unweighted | dropout", "dropout, unweighted", "dropout, weighted")):
        x, y = A[a], A[b]
        d = 100 * (x.mean() - y.mean())
        boot = []
        for _ in range(10000):
            i, j, k = rng.integers(0, 5, 5), rng.integers(0, 5, 5), rng.integers(0, 1000, 1000)
            boot.append(100 * (x[i][:, k].mean() - y[j][:, k].mean()))
        lo, hi = np.percentile(boot, [2.5, 97.5])
        w = stats.ttest_ind(x.mean(1), y.mean(1), equal_var=False).pvalue
        mx, my = x.sum(0) >= 3, y.sum(0) >= 3
        win, loss = int((mx & ~my).sum()), int((~mx & my).sum())
        mc = stats.binomtest(win, win + loss, 0.5).pvalue
        print(f"  {name:26s} delta {d:+5.1f}  CI [{lo:+.1f}, {hi:+.1f}]  Welch p {w:.3g}  McNemar {win}/{loss} p {mc:.3g}")
    print(f"  interaction (difference of the dropout effect between the two losses): "
          f"{100 * ((A['dropout, unweighted'].mean() - A['ego history, unweighted'].mean()) - (A['dropout, weighted'].mean() - A['ego history, weighted'].mean())):+.1f}")
r0 = [json.load(open(f"{E}/{CELLS['ego history, unweighted']}_s{s}_test_spatial.json"))["per_scenario_results"] for s in range(5)]
col = np.mean([[x["collided"] for x in r] for r in r0]); off = np.mean([[x["off_road"] and not x["collided"] for x in r] for r in r0])
st = np.array([x.get("route_progress") is None for x in sorted(r0[0], key=lambda x: x["scenario_id"])])
arr = load(CELLS["ego history, unweighted"], "test", "arrival")
print(f"new cell, test: collided {100 * col:.1f}  off-road only {100 * off:.1f}  arrival moving {100 * arr[:, ~st].mean():.1f}  stationary {100 * arr[:, st].mean():.1f}")
