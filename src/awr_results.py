"""Report revision: AWR at tau 0.1 (5 seeds, test and test2) against the unweighted BC and the reported AWR (tau 0.25).
Same statistics as cell_results.py. Usage: python awr_results.py
"""
import glob, sys
import numpy as np
from scipy import stats
import cell_results as C  # prints the 2x2 first
E = C.E
BC = "step7_sbc_drop10_w256d4_normloss_spatial_lr3e4"
NEW = "step10_awr_t01_w256d4_normloss_spatial_lr1e4"
OLD = ["step6_awr_t025_w256d4_normloss_spatial"]
print("reported AWR candidates", OLD)
print("\n==== AWR tau 0.1")
for split in ("test", "test2"):
    rng = np.random.default_rng(0)
    b, n = C.load(BC, split, "arrival"), C.load(NEW, split, "arrival")
    sn = 100 * C.load(NEW, split, "success").mean(1)
    a = 100 * n.mean(1)
    print(f"{split}: AWR t0.1 arrival {a.mean():.1f} +- {a.std(ddof=1):.1f} success {sn.mean():.1f} +- {sn.std(ddof=1):.1f} seeds {np.round(a, 1)}   BC {100 * b.mean():.1f}")
    for name, y in [("vs BC unweighted", b)] + [(f"vs {o}", C.load(o, split, "arrival")) for o in OLD]:
        d = 100 * (n.mean() - y.mean()); boot = []
        for _ in range(10000):
            i, j, k = rng.integers(0, 5, 5), rng.integers(0, 5, 5), rng.integers(0, 1000, 1000)
            boot.append(100 * (n[i][:, k].mean() - y[j][:, k].mean()))
        lo, hi = np.percentile(boot, [2.5, 97.5])
        w = stats.ttest_ind(n.mean(1), y.mean(1), equal_var=False).pvalue
        mx, my = n.sum(0) >= 3, y.sum(0) >= 3
        win, loss = int((mx & ~my).sum()), int((~mx & my).sum())
        print(f"   {name}: delta {d:+.1f} CI [{lo:+.1f}, {hi:+.1f}] Welch p {w:.3g} McNemar {win}/{loss} p {stats.binomtest(win, win + loss, 0.5).pvalue:.3g}")
